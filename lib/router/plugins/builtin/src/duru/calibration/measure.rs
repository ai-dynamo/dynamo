// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline measurement processing. Only engine submission, draining and cache reset are callbacks.
use super::super::{
    DuruError, Result,
    events::{Event, EventData, Work},
};
use super::{
    Calibration, Decode, DecodePoint, Prefill,
    plan::{Case, METRIC, Plan},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Seek, SeekFrom, Write},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
fn err(e: impl std::fmt::Display) -> DuruError {
    DuruError(e.to_string())
}
pub fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(err)?;
    let temporary = parent.join(format!(".duru-{:016x}.tmp", fastrand::u64(..)));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(err)?;
    let result = (|| {
        serde_json::to_writer_pretty(&mut file, value).map_err(err)?;
        file.write_all(b"\n").map_err(err)?;
        drop(file);
        std::fs::rename(&temporary, path).map_err(err)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Point {
    #[serde(flatten)]
    pub case: Case,
    pub wall_ms: f64,
    #[serde(rename = "measured_K", skip_serializing_if = "Option::is_none")]
    pub measured_k: Option<f64>,
}
impl Point {
    fn valid(&self) -> bool {
        self.wall_ms.is_finite()
            && self.wall_ms > 0.0
            && (matches!(self.case, Case::Prefill { .. })
                || self.measured_k.is_some_and(|k| k.is_finite() && k > 0.0))
    }
}
pub fn fit(points: &[Point], plan: &Plan, contract: &Value) -> Result<Calibration> {
    let prefill: BTreeMap<_, _> = points
        .iter()
        .filter_map(|r| match r.case {
            Case::Prefill { p, d, .. } => Some(((p, d), r.wall_ms)),
            _ => None,
        })
        .collect();
    let expected: BTreeSet<_> = plan
        .p
        .iter()
        .flat_map(|p| plan.d.iter().map(move |d| (*p, *d)))
        .collect();
    if prefill.keys().copied().collect::<BTreeSet<_>>() != expected {
        return Err(err("Incomplete prefill grid"));
    }
    let decode: Vec<_> = points
        .iter()
        .filter(|r| matches!(r.case, Case::Decode { .. }))
        .collect();
    let actual: BTreeSet<_> = decode
        .iter()
        .filter_map(|r| match r.case {
            Case::Decode { k, .. } => Some(k),
            _ => None,
        })
        .collect();
    if actual != plan.k.iter().copied().collect() {
        return Err(err("Incomplete decode grid"));
    }
    let mut grid = decode
        .into_iter()
        .map(|r| {
            Ok(DecodePoint {
                k: r.measured_k
                    .ok_or_else(|| err("missing measured context"))?,
                wall_ms: r.wall_ms,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    grid.sort_by(|a, b| a.k.total_cmp(&b.k));
    let result = Calibration {
        schema_version: 1,
        timing_metric: METRIC.into(),
        runtime_contract: contract.clone(),
        max_prefill: plan.max_prefill,
        prefill: Prefill {
            p: plan.p.iter().map(|v| *v as f64).collect(),
            d: plan.d.iter().map(|v| *v as f64).collect(),
            discontinuities: plan.discontinuities.clone(),
            wall_ms: plan
                .p
                .iter()
                .map(|p| plan.d.iter().map(|d| prefill[&(*p, *d)]).collect())
                .collect(),
        },
        decode: Decode { grid },
    };
    result.validate(contract)?;
    Ok(result)
}
#[derive(Serialize)]
pub struct Sample {
    pub wall_ms: f64,
    #[serde(rename = "K", skip_serializing_if = "Option::is_none")]
    pub k: Option<f64>,
    #[serde(flatten)]
    pub details: BTreeMap<String, Value>,
}
pub fn decode_window(
    events: &[(usize, f64, f64)],
    prompt: usize,
    warmup: usize,
    expected: usize,
) -> Result<Sample> {
    if events.last().map(|e| e.0) != Some(expected) {
        return Err(err("Request did not produce its required output length"));
    }
    if events
        .iter()
        .any(|(_, b, e)| !b.is_finite() || !e.is_finite() || e <= b)
        || events
            .windows(2)
            .any(|v| v[1].0 <= v[0].0 || v[1].2 < v[0].2)
    {
        return Err(err("invalid decode intervals or token progression"));
    }
    let usable: Vec<_> = events
        .iter()
        .filter(|e| warmup < e.0 && e.0 < expected)
        .collect();
    if usable.len() < 2 {
        return Err(err("Insufficient streaming observations"));
    }
    let first = usable[0];
    let last = usable[usable.len() - 1];
    let steps = last.0 - first.0;
    if steps < expected.saturating_sub(warmup + 2).saturating_div(2).max(1) || last.2 <= first.2 {
        return Err(err("Too much of the decode window was unobserved"));
    }
    // Compensated summation keeps small service intervals accurate in long traces.
    let (mut elapsed, mut correction) = (0.0, 0.0);
    for pair in usable.windows(2) {
        let (_, begin, end) = *pair[1];
        // Async scheduling can start this step before the preceding output arrives.
        let value = end - begin.max(pair[0].2) - correction;
        let sum = elapsed + value;
        correction = (sum - elapsed) - value;
        elapsed = sum;
    }
    let details = BTreeMap::from([
        ("first_count".into(), json!(first.0)),
        ("last_count".into(), json!(last.0)),
        ("steps".into(), json!(steps)),
        ("elapsed_s".into(), json!(elapsed)),
        ("events".into(), json!(events)),
    ]);
    Ok(Sample {
        wall_ms: 1000.0 * elapsed / steps as f64,
        k: Some(prompt as f64 + (first.0 + last.0 - 1) as f64 / 2.0),
        details,
    })
}
pub struct Response {
    pub output_tokens: usize,
    pub cached_tokens: usize,
}
pub trait Adapter {
    fn submit(&mut self, prompt: &[usize], count: usize, id: &str, salt: &str) -> Result<Response>;
    fn drain(&mut self) -> Result<()>;
    fn reset(&mut self) -> Result<()>;
}
#[derive(Serialize, Deserialize)]
struct Checkpoint {
    fingerprint: String,
    points: Vec<Value>,
}
struct Probe<'a, A> {
    adapter: &'a mut A,
    ledger: &'a Path,
    offset: u64,
    serial: usize,
    attempt: u128,
    cap: usize,
}
impl<A: Adapter> Probe<'_, A> {
    fn request(
        &mut self,
        prompt: &[usize],
        count: usize,
        salt: &str,
    ) -> Result<(Response, Vec<Work>)> {
        if prompt.len().checked_add(count).is_none_or(|n| n > self.cap) {
            return Err(err("Calibration request exceeds context limit"));
        }
        self.serial += 1;
        let id = format!("duru-calibration-{}-{}", self.attempt, self.serial);
        let response = self.adapter.submit(prompt, count, &id, salt)?;
        self.adapter.drain()?;
        let mut stream = BufReader::new(File::open(self.ledger).map_err(err)?);
        stream.seek(SeekFrom::Start(self.offset)).map_err(err)?;
        let mut line = String::new();
        let mut steps = Vec::new();
        while stream.read_line(&mut line).map_err(err)? > 0 {
            let event: Event = serde_json::from_str(&line).map_err(err)?;
            if let EventData::AcceptedOutput { steps: batch } = event.data {
                steps.extend(
                    batch
                        .into_iter()
                        .filter(|s| s.identity.client_request_id == id && s.accepted),
                );
            }
            line.clear();
        }
        self.offset = stream.stream_position().map_err(err)?;
        if response.output_tokens != count
            || steps.iter().map(|s| s.generated_tokens).sum::<usize>() != count
        {
            return Err(err("Accepted-token ledger does not match request output"));
        }
        Ok((response, steps))
    }
}
pub struct Run<'a> {
    pub directory: &'a Path,
    pub ledger: &'a Path,
    pub identity_json: &'a str,
    pub resume: bool,
}
pub fn measure<A: Adapter>(run: Run<'_>, adapter: &mut A) -> Result<Calibration> {
    let mut identity: Value = serde_json::from_str(run.identity_json).map_err(err)?;
    if identity["prompt_sampling"] != "fastrand_v1" {
        return Err(err("unsupported calibration prompt sampler"));
    }
    if identity["decode_timing"] != "nonoverlapping_step_intervals_v2" {
        return Err(err("unsupported calibration decode timing method"));
    }
    fn canonical(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.sort_keys();
                for item in map.values_mut() {
                    canonical(item);
                }
            }
            Value::Array(array) => {
                for item in array {
                    canonical(item);
                }
            }
            _ => {}
        }
    }
    canonical(&mut identity);
    let fingerprint = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&identity).map_err(err)?)
    );
    let plan: Plan = serde_json::from_value(identity["plan"].clone()).map_err(err)?;
    let contract = &identity["contract"];
    let vocab = identity["vocab_size"]
        .as_u64()
        .ok_or_else(|| err("invalid vocabulary size"))? as usize;
    if vocab < 512
        || plan.timing_metric != METRIC
        || contract["timing_metric"] != METRIC
        || plan.repeats == 0
        || plan.warmups == 0
    {
        return Err(err("invalid calibration timing, vocabulary or repetitions"));
    }
    let checkpoint = run.directory.join("checkpoint.json");
    let mut points = if run.directory.exists() {
        if !run.resume {
            return Err(err("Calibration directory already exists"));
        }
        let saved: Checkpoint =
            serde_json::from_reader(File::open(&checkpoint).map_err(err)?).map_err(err)?;
        if saved.fingerprint != fingerprint {
            return Err(err(
                "Cannot resume a changed measurement method, plan, vocabulary, or runtime contract",
            ));
        }
        saved
            .points
            .into_iter()
            .filter_map(|r| serde_json::from_value::<Point>(r).ok())
            .collect::<Vec<_>>()
    } else {
        let parent = run
            .directory
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent).map_err(err)?;
        let staging = parent.join(format!(".duru-calibration-{:016x}", fastrand::u64(..)));
        std::fs::create_dir(&staging).map_err(err)?;
        let result = (|| {
            atomic_json(&staging.join("plan.json"), &identity["plan"])?;
            atomic_json(&staging.join("contract.json"), contract)?;
            atomic_json(
                &staging.join("checkpoint.json"),
                &Checkpoint {
                    fingerprint: fingerprint.clone(),
                    points: vec![],
                },
            )?;
            std::fs::rename(&staging, run.directory).map_err(err)
        })();
        if result.is_err() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        result?;
        vec![]
    };
    let planned: BTreeSet<_> = plan.cases.iter().map(Case::key).collect();
    points.retain(|r| r.valid() && planned.contains(&r.case.key()));
    let mut done: BTreeSet<_> = points.iter().map(|r| r.case.key()).collect();
    let attempt = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(err)?
        .as_nanos();
    let mut probe = Probe {
        adapter,
        ledger: run.ledger,
        offset: run.ledger.metadata().map_err(err)?.len(),
        serial: 0,
        attempt,
        cap: plan.cap,
    };
    let (mut current_d, mut prefix) = (None, vec![]);
    for case in &plan.cases {
        if done.contains(&case.key()) {
            continue;
        }
        let (d, p, count, salt) = match case {
            Case::Prefill { p, d, .. } => {
                let salt = format!("duru-calibration-{attempt}-D{d}");
                if current_d != Some(*d) {
                    probe.adapter.reset()?;
                    current_d = Some(*d);
                    let mut rng = fastrand::Rng::with_seed(*d as u64);
                    prefix = (0..*d).map(|_| rng.usize(100..vocab - 2)).collect();
                    if *d > 0 {
                        let mut prompt = prefix.clone();
                        prompt.push(vocab - 1);
                        probe.request(&prompt, 1, &salt)?;
                    }
                }
                (*d, *p, 1, salt)
            }
            Case::Decode { k, .. } => {
                probe.adapter.reset()?;
                current_d = None;
                prefix.clear();
                (
                    0,
                    *k,
                    plan.decode_tokens,
                    format!("duru-calibration-{attempt}-K{k}"),
                )
            }
        };
        let mut samples = Vec::new();
        for rep in 0..plan.warmups + plan.repeats {
            let mut rng = fastrand::Rng::with_seed(
                (p as u64)
                    .wrapping_mul(65537)
                    .wrapping_add(rep as u64)
                    .wrapping_add((d as u64).rotate_left(32)),
            );
            let prompt: Vec<_> = prefix
                .iter()
                .copied()
                .chain((0..p).map(|_| rng.usize(100..vocab - 2)))
                .collect();
            let (response, mut steps) = probe.request(&prompt, count, &salt)?;
            let sample = match case {
                Case::Prefill { .. } => {
                    if response.cached_tokens != d
                        || steps.len() != 1
                        || steps[0].p != p
                        || steps[0].d != d
                    {
                        return Err(err(
                            "Observed prefill/cache shape differs from planned point",
                        ));
                    }
                    Sample {
                        wall_ms: 1000.0 * (steps[0].end - steps[0].scheduled_at),
                        k: None,
                        details: BTreeMap::new(),
                    }
                }
                Case::Decode { .. } => {
                    steps.sort_by(|a, b| a.end.total_cmp(&b.end));
                    let mut tokens = 0;
                    let events: Vec<_> = steps
                        .iter()
                        .filter_map(|s| {
                            tokens += s.generated_tokens;
                            (s.generated_tokens > 0).then_some((tokens, s.scheduled_at, s.end))
                        })
                        .collect();
                    decode_window(&events, p, plan.decode_warmup_tokens, count)?
                }
            };
            if !sample.wall_ms.is_finite() || sample.wall_ms <= 0.0 {
                return Err(err("Calibration timing must be finite and positive"));
            }
            let mut output = OpenOptions::new()
                .append(true)
                .create(true)
                .open(run.directory.join("samples.jsonl"))
                .map_err(err)?;
            serde_json::to_writer(&mut output,&json!({"case":case,"repeat":rep,"attempt":attempt.to_string(),"sample":sample,"steps":steps})).map_err(err)?;
            output.write_all(b"\n").map_err(err)?;
            if rep >= plan.warmups {
                samples.push(sample);
            }
        }
        let mut times: Vec<_> = samples.iter().map(|s| s.wall_ms).collect();
        times.sort_by(f64::total_cmp);
        let middle = times.len() / 2;
        let wall_ms = if times.len() % 2 == 0 {
            (times[middle - 1] + times[middle]) / 2.0
        } else {
            times[middle]
        };
        let row = Point {
            case: case.clone(),
            wall_ms,
            measured_k: if matches!(case, Case::Decode { .. }) {
                Some(samples.iter().filter_map(|s| s.k).sum::<f64>() / samples.len() as f64)
            } else {
                None
            },
        };
        if !row.valid() {
            return Err(err("Calibration point must be finite and positive"));
        }
        points.push(row);
        atomic_json(
            &checkpoint,
            &Checkpoint {
                fingerprint: fingerprint.clone(),
                points: points
                    .iter()
                    .map(serde_json::to_value)
                    .collect::<std::result::Result<_, _>>()
                    .map_err(err)?,
            },
        )?;
        done.insert(case.key());
    }
    let result = fit(&points, &plan, contract)?;
    atomic_json(&run.directory.join("calibration.json"), &result)?;
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_ignores_idle_gaps_and_terminal_event() {
        let events: Vec<_> = (1..=20).map(|n| (n, n as f64, n as f64 + 0.01)).collect();
        let result = decode_window(&events, 32, 8, 20).unwrap();
        assert!((result.wall_ms - 10.0).abs() < 1e-10);
        assert_eq!(result.k, Some(45.5));
    }
    #[test]
    fn decode_counts_overlaps_once_and_excludes_idle_time() {
        let events = [
            (1, 0.000, 0.016),
            (2, 0.008, 0.024), // 8 ms after the first completion
            (3, 0.016, 0.032), // 8 ms
            (4, 0.050, 0.060), // 10 ms, after an idle gap
            (5, 0.060, 0.080), // terminal event
        ];
        let result = decode_window(&events, 32, 0, 5).unwrap();
        assert!((result.wall_ms - 26.0 / 3.0).abs() < 1e-10);
    }
    #[test]
    fn decode_rejects_missing_output() {
        assert!(decode_window(&[(1, 1.0, 1.1)], 32, 0, 20).is_err());
    }
}
