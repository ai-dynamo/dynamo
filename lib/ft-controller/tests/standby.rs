// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The real controller binary against independent loopback front ends and launchers.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use axum::{
    Json, Router,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};

#[derive(Default)]
struct Rank {
    status: String,
    orders: Vec<Value>,
    launch: Option<Value>,
    polls: usize,
    wakes: usize,
    probes: usize,
    pending: bool,
    failed: bool,
    lost_receipt: bool,
    wrong_id: bool,
    incomplete: bool,
    drop_order: bool,
    block_wake: bool,
}

type State = Arc<Mutex<Rank>>;

async fn serve(id: usize, state: State, uid: String) -> String {
    let report = state.clone();
    let orders = state.clone();
    let probe = state.clone();
    let launcher = state.clone();
    let expected = uid.clone();
    let app = Router::new();
    let app = app.route("/health", get(|| async { StatusCode::OK }));
    let app = app.route(
        "/v1/models",
        get(|| async { Json(json!({"data":[{"id":"test"}]})) }),
    );
    let app = app.route(
        "/v1/completions",
        post(move |Json(body): Json<Value>| async move {
            if body["max_tokens"] != 8 {
                let block = {
                    let mut rank = probe.lock().unwrap();
                    rank.wakes += 1;
                    rank.block_wake
                };
                if block {
                    std::future::pending::<()>().await;
                }
            }
            let mut rank = probe.lock().unwrap();
            if body["max_tokens"] == 8 {
                assert_eq!(body["ignore_eos"], true);
                rank.probes += 1;
            }
            let tokens = if rank.incomplete {
                json!(1)
            } else {
                body["max_tokens"].clone()
            };
            Json(json!({"usage":{"completion_tokens":tokens}}))
        }),
    );
    let app = app.route(
        "/v1/fault_tolerance/status",
        get(move || async move {
            let mut r = report.lock().unwrap();
            r.polls += 1;
            let mut item = json!({"id":id,"status":r.status});
            if r.wrong_id {
                item["id"] = Value::Null;
            }
            if let Some(order) = r.orders.last() {
                item["last_ft_request_id"] = order["request_id"].clone();
                let state = if r.failed {
                    "failed"
                } else if r.pending {
                    "recovering"
                } else {
                    "completed"
                };
                item["ft_state"] = json!(state);
            }
            Json(json!({"schema_version":1,"total_engines":1,"engines":[item]}))
        }),
    );
    let app = app.route(
        "/v1/fault_tolerance/apply",
        post(move |Json(body): Json<Value>| async move {
            let mut r = orders.lock().unwrap();
            if r.drop_order && body["instruction"] == "scale_up" {
                return StatusCode::SERVICE_UNAVAILABLE;
            }
            r.pending = body["instruction"] == "scale_up";
            r.status = "healthy".into();
            r.orders.push(body);
            if r.pending && r.lost_receipt {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::ACCEPTED
            }
        }),
    );
    let inspect = get(move |h: HeaderMap| async move {
        assert_eq!(h["authorization"], "Bearer test-only");
        let r = launcher.lock().unwrap();
        Json(json!({
            "rank": id, "size": 4, "pod_uid": expected,
            "state": if r.launch.is_some() { "started" } else { "standby" },
            "request_id": r.launch.as_ref().map(|x| &x["request_id"]),
        }))
    });
    let launch = inspect.post(move |h: HeaderMap, Json(body): Json<Value>| async move {
        assert_eq!(h["authorization"], "Bearer test-only");
        assert_eq!(body["pod_uid"], uid);
        let mut r = state.lock().unwrap();
        assert!(r.launch.replace(body).is_none(), "duplicate launch");
        r.status = "healthy".into();
        // Lose the first reply after spawning the replacement.
        StatusCode::SERVICE_UNAVAILABLE
    });
    let app = app.route(&format!("/ranks/{id}"), launch);
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = socket.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
    format!("http://{addr}")
}

async fn wait_for(label: &str, mut ready: impl FnMut() -> bool) {
    timeout(Duration::from_secs(8), async {
        while !ready() {
            sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timeout waiting for {label}"));
}

fn journal(dir: &Path) -> Value {
    std::fs::read(dir.join("test.round.json"))
        .ok()
        .map(|data| serde_json::from_slice(&data).unwrap())
        .unwrap_or(Value::Null)
}

fn publish(dir: &Path, inventory: &mut Value) {
    inventory["revision"] = json!(inventory["revision"].as_u64().unwrap() + 1);
    std::fs::write(dir.join("next"), serde_json::to_vec(inventory).unwrap()).unwrap();
    std::fs::rename(dir.join("next"), dir.join("inventory")).unwrap();
}

struct World {
    dir: tempfile::TempDir,
    ranks: Vec<State>,
    inventory: Value,
    args: Vec<String>,
}

impl World {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("token"), "test-only").unwrap();
        let mut args = Vec::new();
        let mut ranks = Vec::new();
        let mut slots = Vec::new();
        for id in 0..4 {
            let r = Arc::new(Mutex::new(Rank {
                status: "healthy".into(),
                ..Default::default()
            }));
            let uid = format!("original-{id}");
            let api = serve(id, r.clone(), uid.clone()).await;
            let host = format!("127.0.0.{}", id + 1);
            args.extend([
                "--rank".into(),
                format!("{id}={api}"),
                "--store-host".into(),
                format!("{id}={host}"),
            ]);
            slots.push(json!({"instance":{"api":api,"host":host,"uid":uid,"device":format!("gpu-{id}")},"eligible":true}));
            ranks.push(r);
        }
        let mut inventory = json!({"world":"test","incarnation":"test-1","vllm_build":"mock-68379",
            "ft_scale_up":true,"rpc_port":13345,"slots":slots,"revision":0,
            "valid_until":humantime::format_rfc3339(SystemTime::now()+Duration::from_secs(600)).to_string()});
        publish(dir.path(), &mut inventory);
        Self {
            dir,
            ranks,
            inventory,
            args,
        }
    }

    fn start(&self) -> Child {
        Command::new(env!("CARGO_BIN_EXE_dynamo-ft-controller"))
            .current_dir(self.dir.path())
            .args([
                "--world=test",
                "--state-dir=.",
                "--restore-capacity=standby",
                "--standby-inventory=inventory",
                "--launcher-token-file=token",
                "--poll-interval=25ms",
                "--call-timeout=700ms",
                "--growth-timeout=10s",
                "--capacity-wait-timeout=100ms",
            ])
            .args(&self.args)
            .kill_on_drop(true)
            .spawn()
            .unwrap()
    }

    async fn wait_for_polls(&self, rank: usize) {
        let count = self.ranks[rank].lock().unwrap().polls;
        wait_for("two more status polls", || {
            self.ranks[rank].lock().unwrap().polls >= count + 2
        })
        .await;
    }

    async fn fail(&self, id: usize, remaining: usize) {
        self.ranks[id].lock().unwrap().status = "dead".into();
        for (i, r) in self.ranks.iter().enumerate() {
            if i != id {
                let mut r = r.lock().unwrap();
                if r.status == "healthy" {
                    r.status = "unhealthy".into();
                }
            }
        }
        wait_for("verified shrink", || {
            let r = journal(self.dir.path());
            r["survivors"]
                .as_array()
                .is_some_and(|s| s.len() == remaining)
                && r["capacity"]["serving_restored_at"].is_object()
        })
        .await;
    }

    async fn replace(&mut self, id: usize) -> State {
        let r = Arc::new(Mutex::new(Rank::default()));
        let uid = format!("replacement-{id}");
        let api = serve(id, r.clone(), uid.clone()).await;
        self.inventory["slots"][id]["candidate"] = json!({
            "instance":{"uid":uid,"host":"127.0.0.1","device":format!("spare-{id}"),"api":api},
            "fenced_uid":format!("original-{id}"),"launcher":api,
            "generation":journal(self.dir.path())["capacity"]["generation"]});
        publish(self.dir.path(), &mut self.inventory);
        r
    }
}

#[tokio::test]
async fn restores_two_missing_slots_across_restart_without_replaying_orders() {
    let mut w = World::new().await;
    let dir = w.dir.path().to_owned();
    let mut child = w.start();
    wait_for("formation", || {
        w.ranks.iter().all(|r| r.lock().unwrap().polls >= 2)
    })
    .await;
    w.fail(0, 3).await;
    w.fail(2, 2).await;
    let zero = w.replace(0).await;
    w.wait_for_polls(1).await;
    assert_eq!(w.ranks[1].lock().unwrap().orders.len(), 2);
    let two = w.replace(2).await;
    wait_for("both joiners", || {
        zero.lock().unwrap().launch.is_some() && two.lock().unwrap().launch.is_some()
    })
    .await;
    wait_for("durable launch receipts", || {
        journal(&dir)["capacity"]["growth"]["started"] == json!([0, 2])
    })
    .await;
    let saved = journal(&dir);
    let growth = &saved["capacity"]["growth"];
    let id = &growth["id"];
    assert!(id.is_string());
    for joiner in [&zero, &two] {
        let launch = joiner.lock().unwrap().launch.clone().unwrap();
        assert_eq!(launch["request_id"], *id);
        assert_eq!(launch["master_ip"], "127.0.0.2");
        assert_eq!(launch["rpc_port"], 13345);
    }
    child.kill().await.unwrap();
    let mut child = w.start();
    w.wait_for_polls(1).await;
    assert_eq!(journal(&dir)["capacity"]["growth"], *growth);
    assert_eq!(zero.lock().unwrap().probes, 0);
    for rank in [1, 3] {
        let mut r = w.ranks[rank].lock().unwrap();
        assert_eq!(r.orders.len(), 3);
        assert_eq!(
            r.orders[2],
            json!({"instruction":"scale_up","request_id":id,"params":{"new_data_parallel_size":4}})
        );
        r.pending = false;
    }
    wait_for("verified growth", || {
        journal(&dir)["capacity"]["growth"]["publishing"] == true
    })
    .await;
    assert!(zero.lock().unwrap().probes > 0 && two.lock().unwrap().probes > 0);
    for i in [0, 2] {
        let slot = &mut w.inventory["slots"][i];
        slot["instance"] = slot["candidate"]["instance"].clone();
        slot.as_object_mut().unwrap().remove("candidate");
    }
    w.inventory["published_request_id"] = id.clone();
    publish(&dir, &mut w.inventory);
    wait_for("published routes", || {
        journal(&dir)["capacity"]["capacity_restored_at"].is_object()
    })
    .await;
    assert_eq!(journal(&dir)["survivors"], json!([0, 1, 2, 3]));
    w.ranks[0] = zero;
    w.ranks[2] = two;
    child.kill().await.unwrap();
    let polls = w.ranks[0].lock().unwrap().polls;
    let mut child = w.start();
    wait_for("restored replacement after restart", || {
        w.ranks[0].lock().unwrap().polls > polls + 1
    })
    .await;
    w.fail(3, 3).await;
    assert_eq!(
        w.ranks[0].lock().unwrap().orders[0]["instruction"],
        "scale_down"
    );
    child.kill().await.unwrap();
}

#[tokio::test]
async fn device_alert_is_not_death_and_failed_growth_escalates() {
    let mut w = World::new().await;
    w.args.push("--wake-timeout=20s".into());
    w.ranks[1].lock().unwrap().block_wake = true;
    w.inventory["slots"][1]["eligible"] = json!(false);
    publish(w.dir.path(), &mut w.inventory);
    let mut child = w.start();
    wait_for("device probe", || w.ranks[1].lock().unwrap().wakes > 0).await;
    w.wait_for_polls(0).await;
    assert!(w.ranks.iter().all(|r| r.lock().unwrap().orders.is_empty()));
    w.fail(1, 3).await;
    let replacement = w.replace(1).await;
    w.wait_for_polls(0).await;
    assert!(replacement.lock().unwrap().launch.is_none());
    w.inventory["slots"][1]["eligible"] = json!(true);
    publish(w.dir.path(), &mut w.inventory);
    wait_for("launch", || replacement.lock().unwrap().launch.is_some()).await;
    w.ranks[0].lock().unwrap().failed = true;
    let status = timeout(Duration::from_secs(4), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status.code(), Some(3));
    let record = journal(w.dir.path());
    assert_eq!(record["escalated"], true);
    assert!(record["capacity"]["capacity_restored_at"].is_null());
}

#[tokio::test]
async fn incompatible_inventory_and_dry_run_have_no_side_effects() {
    let mut w = World::new().await;
    let dir = w.dir.path();
    w.inventory["ft_scale_up"] = json!(false);
    publish(dir, &mut w.inventory);
    let mut child = w.start();
    assert_eq!(
        timeout(Duration::from_secs(4), child.wait())
            .await
            .unwrap()
            .unwrap()
            .code(),
        Some(2)
    );
    w.inventory["ft_scale_up"] = json!(true);
    w.inventory["slots"][0]["eligible"] = json!(false);
    publish(dir, &mut w.inventory);
    w.args.push("--dry-run".into());
    let mut child = w.start();
    wait_for("dry run polls", || w.ranks[0].lock().unwrap().polls >= 3).await;
    assert!(w.ranks.iter().all(|rank| {
        let r = rank.lock().unwrap();
        r.orders.is_empty() && r.wakes == 0 && r.launch.is_none()
    }));
    assert!(!dir.join("test.round.json").exists());
    assert!(!dir.join("test.epoch.json").exists());
    child.kill().await.unwrap();
}

#[tokio::test]
async fn stale_inventory_and_invalid_joiner_evidence_block_publication() {
    let mut w = World::new().await;
    let dir = w.dir.path().to_owned();
    let mut child = w.start();
    wait_for("formation", || w.ranks[0].lock().unwrap().polls >= 2).await;
    w.fail(1, 3).await;
    let expiry = w.inventory["valid_until"].clone();
    w.inventory["valid_until"] = json!("2020-01-01T00:00:00Z");
    let replacement = w.replace(1).await;
    w.wait_for_polls(0).await;
    assert_eq!(w.ranks[0].lock().unwrap().orders.len(), 1);
    w.ranks[0].lock().unwrap().lost_receipt = true;
    w.inventory["valid_until"] = expiry;
    w.inventory["slots"][1]["candidate"]["generation"] = json!(0);
    publish(&dir, &mut w.inventory);
    w.wait_for_polls(0).await;
    assert_eq!(w.ranks[0].lock().unwrap().orders.len(), 1);
    w.inventory["slots"][1]["candidate"]["generation"] = json!(1);
    publish(&dir, &mut w.inventory);
    wait_for("matching progress after lost receipt", || {
        replacement.lock().unwrap().launch.is_some()
    })
    .await;
    replacement.lock().unwrap().wrong_id = true;
    for i in [0, 2, 3] {
        w.ranks[i].lock().unwrap().pending = false;
    }
    wait_for("joiner status check", || {
        replacement.lock().unwrap().polls > 1
    })
    .await;
    assert_eq!(replacement.lock().unwrap().probes, 0);
    {
        let mut r = replacement.lock().unwrap();
        r.incomplete = true;
        r.wrong_id = false;
    }
    wait_for("incomplete verification", || {
        replacement.lock().unwrap().probes > 1
    })
    .await;
    assert_eq!(journal(&dir)["capacity"]["growth"]["publishing"], false);
    replacement.lock().unwrap().incomplete = false;
    wait_for("routing gate", || {
        journal(&dir)["capacity"]["growth"]["publishing"] == true
    })
    .await;
    assert_eq!(w.ranks[0].lock().unwrap().orders.len(), 2);
    assert!(journal(&dir)["capacity"]["capacity_restored_at"].is_null());
    let slot = &mut w.inventory["slots"][1];
    slot["instance"] = slot["candidate"]["instance"].clone();
    slot.as_object_mut().unwrap().remove("candidate");
    w.inventory["published_request_id"] = journal(&dir)["capacity"]["growth"]["id"].clone();
    publish(&dir, &mut w.inventory);
    wait_for("middle slot restored", || {
        journal(&dir)["capacity"]["capacity_restored_at"].is_object()
    })
    .await;
    assert_eq!(journal(&dir)["capacity"]["generation"], 2);
    child.kill().await.unwrap();
}

#[tokio::test]
async fn restart_does_not_extend_an_expired_growth_or_launch_twice() {
    let mut w = World::new().await;
    let dir = w.dir.path().to_owned();
    let mut child = w.start();
    wait_for("formation", || w.ranks[0].lock().unwrap().polls >= 2).await;
    w.fail(1, 3).await;
    let replacement = w.replace(1).await;
    wait_for("durable receipt", || {
        journal(&dir)["capacity"]["growth"]["started"] == json!([1])
    })
    .await;
    child.kill().await.unwrap();
    let mut saved = journal(&dir);
    saved["capacity"]["growth"]["deadline"] = json!(SystemTime::UNIX_EPOCH);
    std::fs::write(
        dir.join("test.round.json"),
        serde_json::to_vec(&saved).unwrap(),
    )
    .unwrap();
    w.inventory["valid_until"] = json!("2020-01-01T00:00:00Z");
    publish(&dir, &mut w.inventory);
    let mut restarted = w.start();
    let code = timeout(Duration::from_secs(4), restarted.wait())
        .await
        .unwrap()
        .unwrap()
        .code();
    assert_eq!(code, Some(3));
    assert!(replacement.lock().unwrap().launch.is_some());
    assert_eq!(w.ranks[0].lock().unwrap().orders.len(), 2);
    assert_eq!(journal(&dir)["escalated"], true);
}

#[tokio::test]
async fn restart_during_partial_dispatch_never_replays_growth() {
    let mut w = World::new().await;
    let mut child = w.start();
    w.wait_for_polls(0).await;
    w.fail(1, 3).await;
    w.ranks[2].lock().unwrap().drop_order = true;
    let replacement = w.replace(1).await;
    wait_for("partial receipts", || {
        journal(w.dir.path())["capacity"]["growth"]["accepted"] == json!([0, 3])
    })
    .await;
    child.kill().await.unwrap();
    w.ranks[2].lock().unwrap().drop_order = false;
    let mut restarted = w.start();
    w.wait_for_polls(2).await;
    assert_eq!(w.ranks[0].lock().unwrap().orders.len(), 2);
    assert_eq!(w.ranks[2].lock().unwrap().orders.len(), 1);
    assert!(replacement.lock().unwrap().launch.is_none());
    restarted.kill().await.unwrap();
}

#[tokio::test]
async fn dead_joiner_at_publication_escalates() {
    let mut w = World::new().await;
    let mut child = w.start();
    w.wait_for_polls(0).await;
    w.fail(1, 3).await;
    let replacement = w.replace(1).await;
    wait_for("launch", || replacement.lock().unwrap().launch.is_some()).await;
    for i in [0, 2, 3] {
        w.ranks[i].lock().unwrap().pending = false;
    }
    let dir = w.dir.path();
    wait_for("publication", || {
        journal(dir)["capacity"]["growth"]["publishing"] == true
    })
    .await;
    replacement.lock().unwrap().status = "dead".into();
    let slot = &mut w.inventory["slots"][1];
    slot["instance"] =
        slot.as_object_mut().unwrap().remove("candidate").unwrap()["instance"].clone();
    w.inventory["published_request_id"] = journal(dir)["capacity"]["growth"]["id"].clone();
    publish(dir, &mut w.inventory);
    wait_for("decision", || {
        let record = journal(dir);
        record["escalated"] == true || record["capacity"]["capacity_restored_at"].is_object()
    })
    .await;
    assert_eq!(journal(dir)["escalated"], true);
    assert_eq!(
        timeout(Duration::from_secs(4), child.wait())
            .await
            .unwrap()
            .unwrap()
            .code(),
        Some(3)
    );
}

#[tokio::test]
async fn changed_world_blocks_shrink() {
    let mut w = World::new().await;
    let mut child = w.start();
    w.wait_for_polls(0).await;
    w.inventory["incarnation"] = json!("new-world");
    publish(w.dir.path(), &mut w.inventory);
    for (i, rank) in w.ranks.iter().enumerate() {
        rank.lock().unwrap().status = if i == 0 { "dead" } else { "unhealthy" }.into();
    }
    let code = timeout(Duration::from_secs(4), child.wait())
        .await
        .unwrap()
        .unwrap()
        .code();
    assert_eq!(code, Some(3));
    assert!(w.ranks.iter().all(|r| r.lock().unwrap().orders.is_empty()));
}
