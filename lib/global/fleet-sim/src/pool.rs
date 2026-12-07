// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One pool generation: an AISim replay on its own thread, advanced in
//! lockstep with the fleet.
//!
//! The replay pulls its workload from a [`LockstepSource`]. The source's
//! wakeup is always the end of the current window, so the replay steps
//! there; the source then reports what happened in the window and blocks
//! until the fleet sends the next window and the arrivals in it. Because
//! the replay's clock never passes a window the fleet has not released,
//! the fleet only ever learns about the past.

use std::collections::{HashSet, VecDeque};
use std::mem;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use aisim_core::replay::{
    DirectRequest, ReplayEngineFactory, ReplayTelemetryObserver, ReplayTelemetrySnapshot,
    ReplayTerminalStatus, ReplayWorkloadSource, Replayer,
};
use anyhow::{Context, Result, anyhow, bail};
use uuid::Uuid;

use crate::engine::{FleetComposition, PoolEngineConfig, ScaleTarget};

/// A request reaching the pool at `at_ms`.
pub(crate) struct Arrival {
    pub(crate) at_ms: f64,
    pub(crate) request: DirectRequest,
}

enum Command {
    /// Run until `until_ms`, admitting these arrivals, which are all at or
    /// after the end of the previous window and before `until_ms`.
    Advance {
        until_ms: f64,
        arrivals: Vec<Arrival>,
    },
    /// Admit nothing more; finish what is in flight.
    Finish,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PoolEventKind {
    FirstToken,
    Finished(ReplayTerminalStatus),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PoolEvent {
    pub(crate) uuid: Uuid,
    pub(crate) at_ms: f64,
    pub(crate) kind: PoolEventKind,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KvGauges {
    pub(crate) active_blocks: u64,
    pub(crate) total_blocks: u64,
}

/// What a replay did during one window.
#[derive(Debug, Default)]
pub(crate) struct Progress {
    pub(crate) events: Vec<PoolEvent>,
    /// From the latest telemetry sample, if any yet.
    pub(crate) kv: Option<KvGauges>,
}

enum Message {
    Reached(Progress),
    Done(std::result::Result<Progress, String>),
}

#[derive(Default)]
struct Shared {
    events: Vec<PoolEvent>,
    kv: Option<KvGauges>,
}

impl Shared {
    fn take(&mut self) -> Progress {
        Progress {
            events: mem::take(&mut self.events),
            kv: self.kv,
        }
    }
}

struct LockstepSource {
    commands: Receiver<Command>,
    messages: Sender<Message>,
    shared: Arc<Mutex<Shared>>,
    pending: VecDeque<Arrival>,
    until_ms: f64,
    finishing: bool,
    /// Requests that have emitted a token and not yet terminated.
    started: HashSet<Uuid>,
}

impl LockstepSource {
    fn accept(&mut self, command: Option<Command>) {
        match command {
            Some(Command::Advance { until_ms, arrivals }) => {
                self.until_ms = until_ms;
                self.pending.extend(arrivals);
            }
            Some(Command::Finish) | None => self.finishing = true,
        }
    }

    fn push(&self, event: PoolEvent) {
        self.shared.lock().unwrap().events.push(event);
    }
}

impl ReplayWorkloadSource for LockstepSource {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        let next_arrival = self.pending.front().map(|a| a.at_ms);
        if self.finishing {
            next_arrival
        } else {
            Some(next_arrival.map_or(self.until_ms, |at| at.min(self.until_ms)))
        }
    }

    fn pop_ready(&mut self, now_ms: f64, _cluster_in_flight: usize) -> Result<Vec<DirectRequest>> {
        if !self.finishing && now_ms >= self.until_ms {
            let progress = self.shared.lock().unwrap().take();
            if self.messages.send(Message::Reached(progress)).is_err() {
                self.finishing = true;
            } else {
                let command = self.commands.recv().ok();
                self.accept(command);
            }
        }
        let mut ready = Vec::new();
        while self.pending.front().is_some_and(|a| a.at_ms <= now_ms) {
            ready.push(self.pending.pop_front().unwrap().request);
        }
        Ok(ready)
    }

    fn on_output_token(&mut self, uuid: Uuid, _token_id: u32, now_ms: f64) -> Result<()> {
        if self.started.insert(uuid) {
            self.push(PoolEvent {
                uuid,
                at_ms: now_ms,
                kind: PoolEventKind::FirstToken,
            });
        }
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        uuid: Uuid,
        now_ms: f64,
        status: ReplayTerminalStatus,
    ) -> Result<()> {
        self.started.remove(&uuid);
        self.push(PoolEvent {
            uuid,
            at_ms: now_ms,
            kind: PoolEventKind::Finished(status),
        });
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.finishing && self.pending.is_empty()
    }
}

struct KvObserver(Arc<Mutex<Shared>>);

impl ReplayTelemetryObserver for KvObserver {
    fn on_sample(&mut self, snapshot: ReplayTelemetrySnapshot) -> anyhow::Result<()> {
        let mut kv = KvGauges::default();
        for rank in &snapshot.decode_scheduler_metrics {
            kv.active_blocks += rank.active_blocks;
            kv.total_blocks += rank.total_blocks;
        }
        self.0.lock().unwrap().kv = Some(kv);
        Ok(())
    }
}

/// Handle to a pool generation's replay thread.
pub(crate) struct PoolReplay {
    commands: Sender<Command>,
    messages: Receiver<Message>,
    thread: Option<JoinHandle<()>>,
    scale: Arc<ScaleTarget>,
    label: String,
}

impl PoolReplay {
    /// Start a replay of `engine`, idle until the first [`Self::advance`].
    /// Telemetry is sampled every `telemetry_interval_ms`.
    pub(crate) fn spawn(
        label: String,
        engine: &PoolEngineConfig,
        telemetry_interval_ms: f64,
    ) -> Result<Self> {
        let spec = engine
            .replay_spec()
            .with_context(|| format!("pool {label}: invalid engine config"))?;
        let scale = Arc::new(ScaleTarget::default());
        let (command_tx, command_rx) = mpsc::channel();
        let (message_tx, message_rx) = mpsc::channel();
        let composition = FleetComposition {
            scale: Arc::clone(&scale),
        };
        let thread = thread::Builder::new()
            .name(format!("fleet-sim-{label}"))
            .spawn(move || {
                let outcome = run_replay(
                    spec,
                    composition,
                    command_rx,
                    &message_tx,
                    telemetry_interval_ms,
                );
                let _ = message_tx.send(Message::Done(outcome.map_err(|e| format!("{e:#}"))));
            })
            .context("spawn pool replay thread")?;
        Ok(Self {
            commands: command_tx,
            messages: message_rx,
            thread: Some(thread),
            scale,
            label,
        })
    }

    /// Release the window ending at `until_ms`. Collect the result with
    /// [`Self::progress`], so that all pools can run their windows at once.
    pub(crate) fn advance(&self, until_ms: f64, arrivals: Vec<Arrival>) -> Result<()> {
        self.commands
            .send(Command::Advance { until_ms, arrivals })
            .map_err(|_| anyhow!("pool {}: replay stopped early", self.label))
    }

    pub(crate) fn progress(&mut self) -> Result<Progress> {
        match self.messages.recv() {
            Ok(Message::Reached(progress)) => Ok(progress),
            Ok(Message::Done(Err(error))) => bail!("pool {}: replay failed: {error}", self.label),
            Ok(Message::Done(Ok(_))) | Err(_) => {
                self.join()?;
                bail!("pool {}: replay stopped early", self.label)
            }
        }
    }

    pub(crate) fn set_workers(&self, engine: &PoolEngineConfig) {
        self.scale.request(engine);
    }

    /// Admit nothing more; let the replay finish its in-flight work in the
    /// background. [`Self::finish`] collects it.
    pub(crate) fn retire(&self) {
        self.scale.stop();
        let _ = self.commands.send(Command::Finish);
    }

    /// Finish in-flight work and return what happened since the last window.
    pub(crate) fn finish(mut self) -> Result<Progress> {
        self.retire();
        let mut tail = Progress::default();
        loop {
            match self.messages.recv() {
                Ok(Message::Reached(progress)) => {
                    tail.events.extend(progress.events);
                    tail.kv = progress.kv.or(tail.kv);
                }
                Ok(Message::Done(Ok(progress))) => {
                    tail.events.extend(progress.events);
                    tail.kv = progress.kv.or(tail.kv);
                    break;
                }
                Ok(Message::Done(Err(error))) => {
                    bail!("pool {}: replay failed: {error}", self.label)
                }
                Err(_) => break,
            }
        }
        self.join()?;
        Ok(tail)
    }

    fn join(&mut self) -> Result<()> {
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow!("pool {}: replay thread panicked", self.label))?;
        }
        Ok(())
    }
}

impl Drop for PoolReplay {
    fn drop(&mut self) {
        self.scale.stop();
        let _ = self.commands.send(Command::Finish);
    }
}

fn run_replay(
    spec: aisim_core::replay::ReplaySpec,
    composition: FleetComposition,
    commands: Receiver<Command>,
    messages: &Sender<Message>,
    telemetry_interval_ms: f64,
) -> Result<Progress> {
    let shared = Arc::new(Mutex::new(Shared::default()));
    let first = commands.recv().ok();
    let mut source = LockstepSource {
        commands,
        messages: messages.clone(),
        shared: Arc::clone(&shared),
        pending: VecDeque::new(),
        until_ms: 0.0,
        finishing: false,
        started: Default::default(),
    };
    source.accept(first);
    if source.finishing {
        return Ok(Progress::default());
    }
    Replayer::with_composition(spec, ReplayEngineFactory::default(), composition)?
        .with_telemetry_observer(
            telemetry_interval_ms,
            Box::new(KvObserver(Arc::clone(&shared))),
        )?
        .run_with_source(Box::new(source))?;
    let progress = shared.lock().unwrap().take();
    Ok(progress)
}
