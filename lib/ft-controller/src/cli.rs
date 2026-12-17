// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command line of the `dynamo-ft-controller` binary.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, anyhow, bail, ensure};
use clap::{Parser, ValueEnum};
use reqwest::Url;

use crate::controller::{MAX_DURATION, Settings};
use crate::decision::Policy;
use crate::escalate::{check_world_name, render};

/// How often a standing problem (ranks that never answer while forming, and
/// ranks that are dead or unreachable while no survivor's fault has started
/// the recovery deadline) is logged again.
pub const REMIND_EVERY: Duration = Duration::from_secs(30);

/// One decider per vLLM fault-tolerance world. Watches every rank's front
/// end and recovers the world through vLLM's fault-tolerance API, or
/// escalates (exit code 3) when it cannot.
#[derive(Clone, Debug, Parser)]
#[command(name = "dynamo-ft-controller", version)]
pub struct Cli {
    /// Name of the world; used in request ids and state file names.
    #[arg(long)]
    pub world: String,

    /// A rank's front-end base URL as RANK=URL; repeat for every rank (for
    /// example 0=http://10.0.0.5:8000). RANK is the global data-parallel
    /// rank, which the front end reports as its engine id.
    #[arg(long = "rank", value_name = "RANK=URL", required = true, value_parser = parse_rank_url)]
    pub ranks: Vec<(u32, Url)>,

    /// Address RANK hosts the coordination store on (dp_master_ip), as
    /// RANK=HOST. Default: the host of the rank's URL, which must then not be
    /// a loopback address. An explicit loopback address is accepted, for
    /// single-node tests.
    #[arg(long = "store-host", value_name = "RANK=HOST", value_parser = parse_rank_host)]
    pub store_hosts: Vec<(u32, String)>,

    /// Rank hosting the coordination store when the world starts. vLLM 0.34.0
    /// always hosts it on the lowest live rank, so this must be the lowest
    /// --rank, which is also the default.
    #[arg(long)]
    pub initial_store_rank: Option<u32>,

    /// Port of the first store rebuild; each rebuild takes the next port.
    /// Worlds that share nodes need ranges that do not overlap.
    #[arg(long, default_value_t = 29650)]
    pub store_port_base: u16,

    /// Time between status polls.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "500ms")]
    pub poll_interval: Duration,

    /// Timeout of each status poll and recovery order.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "2s")]
    pub call_timeout: Duration,

    /// During a fault, escalate once a rank has been unreachable this long:
    /// its status calls fail (no connection, a timeout, or any non-2xx answer
    /// such as HTTP 503 or 401), and nothing proves it dead, so no round can
    /// recover the world without it. A survivor of a sent round gets the same
    /// time; a recovery already in flight that no round of this incident
    /// started (for example one sent before the controller restarted) is
    /// waited for first, up to --recovery-deadline. Without a fault report
    /// from vLLM, an unreachable rank only makes the controller wake idle
    /// survivors. Must be longer than --call-timeout plus --poll-interval: a
    /// status call that hangs counts from when it was sent.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "10s")]
    pub unreachable_grace: Duration,

    /// Wake survivors still healthy this long after a fault is suspected.
    /// With --pause-survivors, also the gap between two pauses of one rank.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "2s")]
    pub wake_after: Duration,

    /// Longest gap between two wakes of one rank. The gap doubles from
    /// --wake-after up to this and stays there while the fault lasts.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "30s")]
    pub wake_max_gap: Duration,

    /// Timeout of a wake request, whose answer is ignored.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "2s")]
    pub wake_timeout: Duration,

    /// Recovery rounds per incident before escalating.
    #[arg(long, default_value_t = 3)]
    pub max_rounds: u32,

    /// Escalate when a round has not ended this long after it was sent: an
    /// order a survivor has not taken up may still start, and one still in
    /// flight has not ended, so no new round can safely follow. Default: a
    /// round may run until the recovery deadline.
    #[arg(long, value_parser = humantime::parse_duration)]
    pub round_timeout: Option<Duration>,

    /// Escalate when the world is not recovered this long after the first
    /// survivor fault: a survivor's first report that is not healthy, a
    /// little before vLLM's own recovery clock starts at its unhealthy. A
    /// rank that reports dead is no survivor, even if it reported a fault
    /// first. A survivor that --pause-survivors may have paused counts only
    /// from its unhealthy: its diagnosing can come from the pause and last a
    /// whole stuck step; --pause-deadline bounds that. Keep it under vLLM's
    /// engine_recovery_timeout_sec (120 s by default). A fault that clears
    /// before any round, with no rank that reported dead, stops it; the next
    /// fault starts it again.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "110s")]
    pub recovery_deadline: Duration,

    /// Send {"abort": true} with retry rounds. vLLM 0.34.0 ignores it.
    #[arg(long)]
    pub retry_abort: bool,

    /// Send vLLM's pause order, instead of a wake, to survivors still
    /// healthy once the pause trigger holds: a rank answered dead in this
    /// incident, or a survivor answers diagnosing or unhealthy, and every
    /// survivor answers its status polls. A paused idle survivor is ready for
    /// a round within about 1 s, instead of after the collective timeout that
    /// a wake leads to (vLLM's --cpu-distributed-timeout-seconds; up to
    /// 1800 s when it is not set). Busy survivors gain nothing, and neither
    /// does any incident after the first scale_down, as vLLM then keeps the
    /// survivors stepping: a pause does not cut short a step stuck on the
    /// dead peer, which still waits for that timeout, for
    /// --all2all-timeout-seconds in a nixl_ep kernel (30 s by default), or
    /// for both in turn. Every rank needs a vLLM build with
    /// vllm-project/vllm#65200 (v0.36.0rc0 or later): after the first HTTP
    /// 400 answer to a pause, no rank gets a pause for the rest of the run,
    /// and survivors are woken instead. A rank still healthy --wake-after
    /// after a pause gets another one, up to 3 per incident, and is then
    /// woken; after a pause that got no answer it is only woken, as that
    /// pause may still arrive. A survivor that still reports diagnosing
    /// --pause-deadline after its last pause escalates. By default vLLM
    /// aborts the unfinished requests of a paused engine. Not yet run on
    /// GPUs.
    #[arg(long)]
    pub pause_survivors: bool,

    /// With --pause-survivors: escalate when a survivor that a pause may have
    /// stopped still reports diagnosing, or stopped answering after it did,
    /// this long after the poll that sent its last pause. Its diagnosing
    /// starts no --recovery-deadline, and vLLM sets no timer on it: it lasts
    /// until the engine's current step ends. That takes about 30 s to 60 s
    /// when vLLM's --cpu-distributed-timeout-seconds and nixl_ep's
    /// --all2all-timeout-seconds are 30 s, up to about 1920 s when
    /// --cpu-distributed-timeout-seconds is not set, and forever in a frozen
    /// engine. A round needs every survivor unhealthy, so one such survivor
    /// blocks it. Set this to about twice the longer of those two vLLM
    /// timeouts, plus 15 s; the default fits both at 30 s. It runs beside
    /// --recovery-deadline. With --pause-survivors it must be longer than
    /// 3 times --call-timeout plus --poll-interval, and shorter than
    /// --recovery-deadline.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "75s")]
    pub pause_deadline: Duration,

    /// Directory for the controller epoch and the last round record.
    #[arg(long, required_unless_present = "dry_run")]
    pub state_dir: Option<PathBuf>,

    /// Command run through `sh -c` when escalating, with the world name in
    /// FT_CONTROLLER_WORLD and the reason in FT_CONTROLLER_REASON. {world}
    /// becomes the world name in single quotes. Read the reason as
    /// "$FT_CONTROLLER_REASON": a template with {reason} is refused, since the reason can carry text
    /// from a front end.
    #[arg(long, value_name = "TEMPLATE")]
    pub escalate_cmd: Option<String>,

    /// Kill the escalation command after this long, with every process it
    /// started in its process group.
    #[arg(long, value_parser = humantime::parse_duration, default_value = "30s")]
    pub escalate_timeout: Duration,

    /// Log decisions only: send no wake, pause or order, run no escalation
    /// command, write no state. Prints FT_CONTROLLER_WOULD_ESCALATE where it
    /// would escalate and goes on watching.
    #[arg(long)]
    pub dry_run: bool,

    /// Log format on stderr.
    #[arg(long, value_enum, default_value_t = LogFormat::Text)]
    pub log_format: LogFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum LogFormat {
    Text,
    Json,
}

/// A validated member of the world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub url: Url,
    pub store_host: String,
}

impl Cli {
    /// Checks the arguments together and returns the members by rank.
    pub fn members(&self) -> Result<BTreeMap<u32, Member>> {
        check_world_name(&self.world).map_err(|reason| anyhow!("--world {reason}"))?;
        let mut members = BTreeMap::new();
        for (rank, url) in &self.ranks {
            let member = Member {
                url: url.clone(),
                store_host: url_host(url)?,
            };
            if members.insert(*rank, member).is_some() {
                bail!("--rank {rank} is given more than once");
            }
        }
        let mut urls = BTreeMap::new();
        for (&rank, member) in &members {
            let url = member.url.as_str().trim_end_matches('/').to_string();
            if let Some(other) = urls.insert(url, rank) {
                bail!(
                    "--rank {other} and --rank {rank} have the same URL {}",
                    member.url
                );
            }
        }
        let mut explicit = BTreeSet::new();
        for (rank, host) in &self.store_hosts {
            ensure!(
                explicit.insert(*rank),
                "--store-host for rank {rank} is given more than once"
            );
            let Some(member) = members.get_mut(rank) else {
                bail!("--store-host names rank {rank}, which is not a member of the world");
            };
            member.store_host = host.clone();
        }
        for (rank, member) in &members {
            if !explicit.contains(rank) && is_local_address(&member.store_host) {
                bail!(
                    "the URL of rank {rank} has the loopback address {}, which the other ranks cannot use as dp_master_ip; \
                     pass --store-host {rank}=<address the other ranks reach> (an explicit loopback address is accepted, for single-node tests)",
                    member.store_host
                );
            }
        }
        let Some(&lowest) = members.keys().next() else {
            bail!("at least one --rank is required");
        };
        if let Some(initial) = self.initial_store_rank {
            ensure!(
                initial == lowest,
                "--initial-store-rank {initial} must be the lowest --rank ({lowest}): vLLM 0.34.0 hosts the coordination store on the lowest live rank"
            );
        }
        let positive = [
            ("--poll-interval", self.poll_interval),
            ("--call-timeout", self.call_timeout),
            ("--unreachable-grace", self.unreachable_grace),
            ("--wake-after", self.wake_after),
            ("--wake-max-gap", self.wake_max_gap),
            ("--wake-timeout", self.wake_timeout),
            ("--recovery-deadline", self.recovery_deadline),
            ("--pause-deadline", self.pause_deadline),
            ("--escalate-timeout", self.escalate_timeout),
        ];
        let round_timeout = self.round_timeout.map(|value| ("--round-timeout", value));
        for (flag, value) in positive.into_iter().chain(round_timeout) {
            ensure!(!value.is_zero(), "{flag} must be positive");
            check_bounded(flag, value)?;
        }
        // A failed status poll counts as unreachable from when it was sent,
        // so one poll that times out must not use up the grace. Both values
        // are bounded above, so the sum cannot overflow.
        let one_slow_poll = self.call_timeout + self.poll_interval;
        ensure!(
            self.unreachable_grace > one_slow_poll,
            "--unreachable-grace must be longer than --call-timeout plus --poll-interval ({}), or one slow status call escalates the world",
            humantime::format_duration(one_slow_poll)
        );
        if self.pause_survivors {
            // The clock starts when the poll that sends a pause starts. That
            // poll's status calls, the pause's answers, the next tick and the
            // next poll's status calls must fit. Each value is at most 1 day.
            let first_look = self.call_timeout * 3 + self.poll_interval;
            ensure!(
                self.pause_deadline > first_look,
                "--pause-deadline must be longer than 3 times --call-timeout plus --poll-interval ({}), or it can run out before a status poll shows a paused survivor",
                humantime::format_duration(first_look)
            );
            ensure!(
                self.pause_deadline < self.recovery_deadline,
                "--pause-deadline must be shorter than --recovery-deadline: a survivor whose pause took at once starts the recovery deadline at about the pause, and the round must still fit after a slower one reports unhealthy"
            );
        }
        ensure!(self.max_rounds >= 1, "--max-rounds must be at least 1");
        if let Some(template) = &self.escalate_cmd {
            render(template, &self.world).map_err(|why| anyhow!("--escalate-cmd: {why}"))?;
        }
        Ok(members)
    }

    pub fn settings(&self) -> Settings {
        Settings {
            world: self.world.clone(),
            poll_interval: self.poll_interval,
            policy: Policy {
                unreachable_grace: self.unreachable_grace,
                wake_after: self.wake_after,
                wake_max_gap: self.wake_max_gap,
                max_rounds: self.max_rounds,
                recovery_deadline: self.recovery_deadline,
                pause_survivors: self.pause_survivors,
                pause_deadline: self.pause_deadline,
            },
            round_timeout: self.round_timeout,
            retry_abort: self.retry_abort,
            store_port_base: self.store_port_base,
            dry_run: self.dry_run,
            remind_every: REMIND_EVERY,
        }
    }
}

/// Durations are bounded, so no deadline computation can overflow.
fn check_bounded(flag: &str, value: Duration) -> Result<()> {
    ensure!(
        value <= MAX_DURATION,
        "{flag} must be at most {}",
        humantime::format_duration(MAX_DURATION)
    );
    Ok(())
}

/// The host of `url`, without the brackets of an IPv6 literal.
fn url_host(url: &Url) -> Result<String> {
    let Some(host) = url.host_str() else {
        bail!("{url} has no host");
    };
    let host = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    Ok(host.to_string())
}

/// Loopback and unspecified addresses, which no other rank can connect to.
fn is_local_address(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|ip| {
        let ip = ip.to_canonical();
        ip.is_loopback() || ip.is_unspecified()
    })
}

fn split_rank(arg: &str, what: &str) -> Result<(u32, String), String> {
    let Some((rank, value)) = arg.split_once('=') else {
        return Err(format!("expected RANK={what}, got {arg:?}"));
    };
    let rank = rank
        .trim()
        .parse()
        .map_err(|error| format!("bad rank {rank:?}: {error}"))?;
    Ok((rank, value.trim().to_string()))
}

fn parse_rank_url(arg: &str) -> Result<(u32, Url), String> {
    let (rank, url) = split_rank(arg, "URL")?;
    let url: Url = url
        .parse()
        .map_err(|error| format!("bad URL {url:?}: {error}"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!("{url} is not an http(s) URL"));
    }
    if url.host_str().is_none() {
        return Err(format!("{url} has no host"));
    }
    Ok((rank, url))
}

fn parse_rank_host(arg: &str) -> Result<(u32, String), String> {
    let (rank, host) = split_rank(arg, "HOST")?;
    if host.is_empty() || host.contains(char::is_whitespace) {
        return Err(format!("bad store host {host:?}"));
    }
    Ok((rank, host))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(
            [
                "dynamo-ft-controller",
                "--world",
                "w1",
                "--state-dir",
                "/tmp/ft",
            ]
            .iter()
            .chain(args),
        )
    }

    fn members_error(args: &[&str]) -> String {
        parse(args).unwrap().members().unwrap_err().to_string()
    }

    #[test]
    fn ranks_and_store_hosts_build_the_membership() {
        let cli = parse(&[
            "--rank",
            "0=http://10.0.0.5:8000",
            "--rank",
            "1=http://[fd00::6]:8000",
            "--rank",
            "2=http://pod-2.world:8000",
            "--store-host",
            "2=10.1.0.2",
        ])
        .unwrap();
        let members = cli.members().unwrap();
        let hosts: Vec<&str> = members.values().map(|m| m.store_host.as_str()).collect();
        assert_eq!(hosts, ["10.0.0.5", "fd00::6", "10.1.0.2"]);
        let settings = cli.settings();
        assert_eq!(settings.poll_interval, Duration::from_millis(500));
        assert_eq!(settings.policy.unreachable_grace, Duration::from_secs(10));
        assert_eq!(settings.policy.wake_max_gap, Duration::from_secs(30));
        assert_eq!(settings.policy.recovery_deadline, Duration::from_secs(110));
        assert_eq!(settings.policy.pause_deadline, Duration::from_secs(75));
        assert_eq!(settings.round_timeout, None, "rounds run to the deadline");
        assert_eq!(settings.store_port_base, 29650);
        assert_eq!(settings.policy.max_rounds, 3);
        assert!(settings.validate().is_ok());
    }

    #[test]
    fn rejects_inconsistent_membership() {
        let duplicate = members_error(&["--rank", "0=http://a:1", "--rank", "0=http://b:1"]);
        assert!(duplicate.contains("more than once"), "{duplicate}");

        let same_url = members_error(&["--rank", "0=http://a:1", "--rank", "1=http://a:1/"]);
        assert!(same_url.contains("same URL"), "{same_url}");

        let stranger = members_error(&["--rank", "0=http://a:1", "--store-host", "1=10.0.0.1"]);
        assert!(stranger.contains("not a member"), "{stranger}");

        let two_ranks = ["--rank", "1=http://a:1", "--rank", "2=http://b:1"];
        let store = members_error(&[&two_ranks[..], &["--initial-store-rank", "2"]].concat());
        assert!(
            store.contains("--initial-store-rank 2 must be the lowest --rank (1)"),
            "{store}"
        );
        let lowest = parse(&[&two_ranks[..], &["--initial-store-rank", "1"]].concat()).unwrap();
        assert!(lowest.members().is_ok());
        assert!(parse(&two_ranks).unwrap().members().is_ok());

        let world = Cli::try_parse_from([
            "x",
            "--world",
            "a b",
            "--state-dir",
            "/tmp",
            "--rank",
            "0=http://a:1",
        ])
        .unwrap();
        assert!(world.members().unwrap_err().to_string().contains("--world"));
    }

    #[test]
    fn loopback_store_hosts_must_be_explicit() {
        for url in [
            "http://127.0.0.1:8000",
            "http://127.1.2.3:8000",
            "http://localhost:8000",
            "http://[::1]:8000",
            "http://[::ffff:127.0.0.1]:8000",
            "http://0.0.0.0:8000",
        ] {
            let rank = format!("0={url}");
            let error = members_error(&["--rank", &rank]);
            assert!(error.contains("--store-host 0="), "{url}: {error}");
        }
        let single_node = parse(&[
            "--rank",
            "0=http://127.0.0.1:8000",
            "--rank",
            "1=http://127.0.0.1:8001",
            "--store-host",
            "0=127.0.0.1",
            "--store-host",
            "1=127.0.0.1",
        ])
        .unwrap();
        let members = single_node.members().unwrap();
        assert!(members.values().all(|m| m.store_host == "127.0.0.1"));
    }

    #[test]
    fn durations_are_positive_and_bounded() {
        let absurd = members_error(&[
            "--rank",
            "0=http://a:1",
            "--recovery-deadline",
            "1000000000y",
        ]);
        assert!(
            absurd.contains("--recovery-deadline must be at most"),
            "{absurd}"
        );
        let zero = members_error(&["--rank", "0=http://a:1", "--round-timeout", "0s"]);
        assert!(zero.contains("--round-timeout must be positive"), "{zero}");
        let wake = members_error(&["--rank", "0=http://a:1", "--wake-after", "2days"]);
        assert!(wake.contains("--wake-after"), "{wake}");
        // A zero gap would wake every healthy survivor on every poll.
        let no_gap = members_error(&["--rank", "0=http://a:1", "--wake-after", "0s"]);
        assert!(no_gap.contains("--wake-after must be positive"), "{no_gap}");
        let explicit = parse(&["--rank", "0=http://a:1", "--round-timeout", "90s"]).unwrap();
        assert!(explicit.members().is_ok());
        assert_eq!(
            explicit.settings().round_timeout,
            Some(Duration::from_secs(90))
        );
        // No duration flag defaults to 7 s, so a swapped field cannot pass.
        let grace = parse(&["--rank", "0=http://a:1", "--unreachable-grace", "7s"]).unwrap();
        assert!(grace.members().is_ok());
        assert_eq!(
            grace.settings().policy.unreachable_grace,
            Duration::from_secs(7)
        );
        let zero_grace = members_error(&["--rank", "0=http://a:1", "--unreachable-grace", "0s"]);
        assert!(
            zero_grace.contains("--unreachable-grace must be positive"),
            "{zero_grace}"
        );
        // One status poll that times out (2 s by default) must not use up
        // the grace on its own, even with the next poll (500 ms) on top.
        for short in ["2s", "2500ms"] {
            let error = members_error(&["--rank", "0=http://a:1", "--unreachable-grace", short]);
            assert!(
                error.contains("--unreachable-grace must be longer"),
                "{short}: {error}"
            );
        }
        let scaled = parse(&[
            "--rank",
            "0=http://a:1",
            "--poll-interval",
            "20ms",
            "--call-timeout",
            "250ms",
            "--unreachable-grace",
            "400ms",
        ])
        .unwrap();
        assert!(scaled.members().is_ok());
    }

    #[test]
    fn pause_survivors_is_off_by_default() {
        let off = parse(&["--rank", "0=http://a:1"]).unwrap();
        assert!(!off.settings().policy.pause_survivors);
        let on = parse(&["--rank", "0=http://a:1", "--pause-survivors"]).unwrap();
        assert!(on.members().is_ok());
        assert!(on.settings().policy.pause_survivors);
    }

    #[test]
    fn pause_deadline_is_checked_only_with_pause_survivors() {
        let rank = ["--rank", "0=http://a:1"];
        let pausing = ["--rank", "0=http://a:1", "--pause-survivors"];
        let on = parse(&pausing).unwrap();
        assert!(on.members().is_ok());
        assert_eq!(on.settings().policy.pause_deadline, Duration::from_secs(75));

        // A survivor whose pause took at once starts the recovery deadline at
        // about the pause, so the pause deadline must end first.
        for long in ["110s", "2m"] {
            let error = members_error(&[&pausing[..], &["--pause-deadline", long]].concat());
            assert!(
                error.contains("must be shorter than --recovery-deadline"),
                "{long}: {error}"
            );
        }
        let short_deadline = [&pausing[..], &["--recovery-deadline", "60s"]].concat();
        let error = members_error(&short_deadline);
        assert!(
            error.contains("must be shorter than --recovery-deadline"),
            "{error}"
        );
        let both = parse(&[&short_deadline[..], &["--pause-deadline", "50s"]].concat()).unwrap();
        assert!(both.members().is_ok());

        // It must outlast the status calls of the poll that sends a pause, the
        // pause's answers, the next tick and the next poll's status calls:
        // 2 s + 2 s + 500 ms + 2 s by default.
        for short in ["6s", "6500ms"] {
            let error = members_error(&[&pausing[..], &["--pause-deadline", short]].concat());
            assert!(
                error.contains("must be longer than 3 times --call-timeout plus --poll-interval"),
                "{short}: {error}"
            );
        }
        let just = parse(&[&pausing[..], &["--pause-deadline", "6501ms"]].concat()).unwrap();
        assert!(just.members().is_ok());

        // Positive and at most 1 day, as every duration, with or without
        // --pause-survivors.
        for args in [&rank[..], &pausing[..]] {
            let zero = members_error(&[args, &["--pause-deadline", "0s"]].concat());
            assert!(zero.contains("--pause-deadline must be positive"), "{zero}");
        }
        let huge = members_error(&[&rank[..], &["--pause-deadline", "2days"]].concat());
        assert!(huge.contains("--pause-deadline must be at most"), "{huge}");

        // Without --pause-survivors the value is unused, so it is not checked
        // against the other flags.
        let unused = parse(&[&rank[..], &["--recovery-deadline", "5s"]].concat()).unwrap();
        assert!(unused.members().is_ok());
        let tiny = parse(&[&rank[..], &["--pause-deadline", "1s"]].concat()).unwrap();
        assert!(tiny.members().is_ok());

        let scaled = parse(&[
            "--rank",
            "0=http://a:1",
            "--pause-survivors",
            "--poll-interval",
            "20ms",
            "--call-timeout",
            "250ms",
            "--unreachable-grace",
            "400ms",
            "--recovery-deadline",
            "5s",
            "--pause-deadline",
            "3s",
        ])
        .unwrap();
        assert!(scaled.members().is_ok());
    }

    #[test]
    fn an_escalation_command_with_the_reason_placeholder_is_refused_at_start() {
        let fine = parse(&[
            "--rank",
            "0=http://a:1",
            "--escalate-cmd",
            r#"kubectl delete pod -l world={world}; notify "$FT_CONTROLLER_REASON""#,
        ])
        .unwrap();
        assert!(fine.members().is_ok());
        let refused = members_error(&[
            "--rank",
            "0=http://a:1",
            "--escalate-cmd",
            "notify {reason}",
        ]);
        assert!(
            refused.starts_with("--escalate-cmd: {reason} is not supported"),
            "{refused}"
        );
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(parse(&["--rank", "http://a:1"]).is_err());
        assert!(parse(&["--rank", "x=http://a:1"]).is_err());
        assert!(parse(&["--rank", "0=ftp://a:1"]).is_err());
        assert!(parse(&["--rank", "0=http://a:1", "--unreachable-grace", "ten"]).is_err());
        // Replaced by --unreachable-grace.
        assert!(parse(&["--rank", "0=http://a:1", "--dead-after", "10s"]).is_err());
        // Removed: a new round follows only once every survivor's order ended.
        assert!(parse(&["--rank", "0=http://a:1", "--checkin-timeout", "10s"]).is_err());
        assert!(parse(&[]).is_err(), "at least one --rank is required");
        // --state-dir is required unless --dry-run.
        assert!(Cli::try_parse_from(["x", "--world", "w", "--rank", "0=http://a:1"]).is_err());
        assert!(
            Cli::try_parse_from(["x", "--world", "w", "--rank", "0=http://a:1", "--dry-run"])
                .is_ok()
        );
    }
}
