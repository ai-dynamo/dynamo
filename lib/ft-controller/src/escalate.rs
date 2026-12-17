// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Escalation: hand a world the FT API cannot recover to its supervisor.
//!
//! The controller always exits non-zero after escalating, so a supervisor
//! restarts the world (today's full restart). An [`Escalator`] adds whatever
//! the host wants on top, such as paging or deleting the world's pods.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use async_trait::async_trait;

/// Hands a world over to its supervisor.
#[async_trait]
pub trait Escalator: Send + Sync {
    /// Called once, right before the controller exits non-zero.
    async fn escalate(&self, world: &str, reason: &str) -> Result<()>;
}

/// Runs `--escalate-cmd`, if one was given, through `sh -c`.
///
/// The command gets the world name and the reason in its environment, as
/// `FT_CONTROLLER_WORLD` and `FT_CONTROLLER_REASON`. The reason can carry
/// text from a front end, such as a vLLM error, so it never becomes part of
/// the command's text: `{world}` in the template becomes the world name in single quotes, and
/// a template with `{reason}` is refused, and nothing runs (see [`render`]).
/// On Unix the command runs in its own process group, and after `timeout`
/// the whole group is killed: the shell and everything it started. A process
/// that starts a session of its own (`setsid`, a daemon) leaves the group and
/// is the command's own job.
#[derive(Clone, Debug)]
pub struct CommandEscalator {
    template: Option<String>,
    timeout: Duration,
}

impl CommandEscalator {
    pub fn new(template: Option<String>, timeout: Duration) -> Self {
        Self { template, timeout }
    }
}

#[async_trait]
impl Escalator for CommandEscalator {
    async fn escalate(&self, world: &str, reason: &str) -> Result<()> {
        let Some(template) = &self.template else {
            return Ok(());
        };
        let rendered = render(template, world).map_err(|why| anyhow!("--escalate-cmd: {why}"))?;
        tracing::warn!(command = %rendered, "running the escalation command");
        let mut command = tokio::process::Command::new("sh");
        command
            .arg("-c")
            .arg(&rendered)
            .env("FT_CONTROLLER_WORLD", world)
            .env("FT_CONTROLLER_REASON", reason)
            .kill_on_drop(true);
        // Its own process group, so a timeout can kill everything it started.
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command
            .spawn()
            .with_context(|| format!("cannot start the escalation command `{rendered}`"))?;
        let waited = tokio::time::timeout(self.timeout, child.wait()).await;
        let Ok(status) = waited else {
            kill_all(&mut child).await;
            bail!(
                "the escalation command did not finish within {:?}; killed it and its process group",
                self.timeout
            );
        };
        let status = status.context("cannot wait for the escalation command")?;
        ensure!(
            status.success(),
            "the escalation command exited with {status}"
        );
        Ok(())
    }
}

/// Kills a timed-out escalation command and everything it started in its
/// process group, then reaps the shell.
async fn kill_all(child: &mut tokio::process::Child) {
    #[cfg(unix)]
    kill_group(child);
    // Kills the shell, if it still runs, and reaps it.
    if let Err(error) = child.kill().await {
        tracing::error!(%error, "cannot kill the escalation command");
    }
}

/// Sends SIGKILL to the process group the shell leads.
#[cfg(unix)]
fn kill_group(child: &tokio::process::Child) {
    let Some(group) = child.id().and_then(|pid| libc::pid_t::try_from(pid).ok()) else {
        return;
    };
    // SAFETY: `killpg` only sends a signal and touches no memory of this
    // process. The shell leads its own group (`process_group(0)`), so its pid
    // is the group id, and it is not reaped yet, so the id cannot have been
    // reused.
    if unsafe { libc::killpg(group, libc::SIGKILL) } != 0 {
        let error = std::io::Error::last_os_error();
        // ESRCH: the whole group is gone already.
        if error.raw_os_error() != Some(libc::ESRCH) {
            tracing::error!(%error, "cannot kill the escalation command's process group");
        }
    }
}

/// Replaces `{world}` with `world`, and refuses a template with `{reason}`.
///
/// The shell parses whatever text a template puts into its command, and no
/// quoting keeps a value from running as code everywhere a template can put
/// it: inside quotes, in a comment, in an arithmetic expression, or in code
/// for another program (`awk '...'`, `sh -c "..."`). So the reason, which
/// can carry text from a front end, is never put into the command's text;
/// the command reads it from `FT_CONTROLLER_REASON`. A world name is put in
/// in single quotes, since it can hold only characters that mean nothing to
/// the shell: ASCII letters, digits, `-`, `_` and `.`, starting with a letter
/// or digit. A template that uses `{world}` gets that checked again, so the
/// guarantee does not rest on the caller. Any other text, braces included, is
/// kept as is.
pub fn render(template: &str, world: &str) -> Result<String, String> {
    if template.contains("{reason}") {
        return Err(
            "{reason} is not supported, as the reason can carry text from a front end \
             and the shell runs text spliced into its command as code. Read the reason \
             from the environment instead, as \"$FT_CONTROLLER_REASON\", and pass it only \
             as data: never to eval, sh -c, ssh or shell arithmetic"
                .to_string(),
        );
    }
    if !template.contains("{world}") {
        return Ok(template.to_string());
    }
    if let Err(reason) = check_world_name(world) {
        return Err(format!(
            "the world name cannot go into a shell command: it {reason}; \
             read it from the environment instead, as \"$FT_CONTROLLER_WORLD\""
        ));
    }
    // In single quotes, so a name such as `2` cannot become part of a
    // redirection (`notify {world}>log`).
    Ok(template.replace("{world}", &format!("'{world}'")))
}

/// Checks a world name, the one validator for `--world` and for `render`.
///
/// A valid name is 1 to 64 ASCII letters, digits, `-`, `_` and `.`, starting
/// with a letter or digit. It then means nothing to the shell wherever it
/// stands, and it is no option either. The error completes the sentence "it
/// ...".
pub fn check_world_name(world: &str) -> Result<(), &'static str> {
    if world.is_empty() || world.len() > 64 {
        return Err("must be 1 to 64 characters");
    }
    if !world
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err("may only use ASCII letters, digits, '-', '_' and '.'");
    }
    if !world.starts_with(|c: char| c.is_ascii_alphanumeric()) {
        return Err("must start with a letter or digit");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_world_name_goes_in_single_quoted_and_other_text_is_kept() {
        for (template, rendered) in [
            (
                "kubectl delete pod -l world={world}",
                "kubectl delete pod -l world='w-1.a_b'",
            ),
            (
                r#"notify "{world} is down" '{world}' {x} {worl {World}"#,
                r#"notify "'w-1.a_b' is down" ''w-1.a_b'' {x} {worl {World}"#,
            ),
            (
                r#"notify "$FT_CONTROLLER_REASON""#,
                r#"notify "$FT_CONTROLLER_REASON""#,
            ),
        ] {
            assert_eq!(render(template, "w-1.a_b").as_deref(), Ok(rendered));
        }
    }

    #[test]
    fn a_numeric_world_name_stays_an_argument_not_a_redirection() {
        assert_eq!(
            render("notify {world}>log", "2").as_deref(),
            Ok("notify '2'>log")
        );
    }

    /// `path` as one POSIX shell word, whatever characters it holds.
    fn shell_quote(path: &std::path::Path) -> String {
        format!("'{}'", path.display().to_string().replace('\'', r"'\''"))
    }

    #[test]
    fn a_template_with_the_reason_placeholder_is_refused() {
        for template in [
            "notify {reason}",
            r#"notify "{reason}""#,
            "notify '{reason}'",
            "notify # {reason}",
            "kill {world}; echo x{reason}x",
        ] {
            let error = render(template, "w").unwrap_err();
            assert!(
                error.starts_with("{reason} is not supported"),
                "{template}: {error}"
            );
            assert!(error.contains(r#""$FT_CONTROLLER_REASON""#), "{error}");
        }
    }

    #[test]
    fn a_world_name_the_shell_could_read_is_refused() {
        let long = "w".repeat(65);
        for world in [
            "",
            "a b",
            "$(x)",
            "a;b",
            "a'b",
            "a\"b",
            "-rf",
            ".x",
            "a*",
            "~a",
            long.as_str(),
        ] {
            let error = render("kill {world}", world).unwrap_err();
            assert!(error.contains("FT_CONTROLLER_WORLD"), "{world:?}: {error}");
        }
        assert!(render("kill {world}", &"w".repeat(64)).is_ok());
    }

    #[test]
    fn a_template_without_the_world_placeholder_takes_any_world_name() {
        assert_eq!(
            render(r#"notify "$FT_CONTROLLER_WORLD""#, "team A").as_deref(),
            Ok(r#"notify "$FT_CONTROLLER_WORLD""#)
        );
    }

    #[tokio::test]
    async fn the_reason_reaches_the_command_as_text_and_never_runs() {
        let dir = tempfile::tempdir().unwrap();
        let ran = dir.path().join("ran");
        let ran = ran.display();
        let reason = format!(
            r#"it's "done" $(touch {ran}) `touch {ran}` '; touch {ran}; ' \ * {{world}} ${{HOME}}"#
        );
        let out = dir.path().join("out");
        for (template, expected) in [
            (
                r#"printf '[%s]' "$FT_CONTROLLER_REASON""#,
                format!("[{reason}]"),
            ),
            (
                r#"printf '[%s]' "reason: ${FT_CONTROLLER_REASON}!""#,
                format!("[reason: {reason}!]"),
            ),
            (
                r#"(printf '[%s|%s]' {world} "$FT_CONTROLLER_REASON") | cat"#,
                format!("[w1|{reason}]"),
            ),
        ] {
            let command = format!("{template} > {}", shell_quote(&out));
            CommandEscalator::new(Some(command), Duration::from_secs(5))
                .escalate("w1", &reason)
                .await
                .unwrap();
            assert_eq!(
                std::fs::read_to_string(&out).unwrap(),
                expected,
                "{template}"
            );
            assert!(
                !dir.path().join("ran").exists(),
                "{template} ran the reason"
            );
        }
    }

    #[tokio::test]
    async fn a_refused_template_runs_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let ran = dir.path().join("ran");
        let template = format!("touch {}; notify {{reason}}", shell_quote(&ran));
        let error = CommandEscalator::new(Some(template), Duration::from_secs(5))
            .escalate("w1", "r")
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("--escalate-cmd: {reason} is not supported"),
            "{error:#}"
        );
        assert!(!ran.exists(), "a refused template ran");
    }

    #[tokio::test]
    async fn runs_the_command_with_the_world_and_reason() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        let template = format!(
            "printf '%s|%s|%s' {{world}} \"$FT_CONTROLLER_REASON\" \"$FT_CONTROLLER_WORLD\" > {}",
            shell_quote(&out)
        );
        CommandEscalator::new(Some(template), Duration::from_secs(5))
            .escalate("w1", "no survivors; it's over")
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&out).unwrap(),
            "w1|no survivors; it's over|w1"
        );
    }

    #[tokio::test]
    async fn reports_failure_and_timeouts() {
        let failing = CommandEscalator::new(Some("exit 7".to_string()), Duration::from_secs(5));
        let error = failing.escalate("w", "r").await.unwrap_err();
        assert!(error.to_string().contains("exited"), "{error:#}");

        let slow = CommandEscalator::new(Some("sleep 5".to_string()), Duration::from_millis(100));
        let error = slow.escalate("w", "r").await.unwrap_err();
        assert!(error.to_string().contains("did not finish"), "{error:#}");

        CommandEscalator::new(None, Duration::from_millis(1))
            .escalate("w", "r")
            .await
            .unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_timeout_kills_everything_the_command_started() {
        let dir = tempfile::tempdir().unwrap();
        let late = dir.path().join("late");
        // A background child is not the shell itself: killing only the
        // shell would leave it to write the file a second later.
        let template = format!("(sleep 1; touch '{}') & wait", late.display());
        let slow = CommandEscalator::new(Some(template), Duration::from_millis(100));
        let error = slow.escalate("w", "r").await.unwrap_err();
        assert!(error.to_string().contains("did not finish"), "{error:#}");
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(!late.exists(), "a process the command started outlived it");
    }
}
