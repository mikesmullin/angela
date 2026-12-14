//! Real-stack smoke (PLAN RUNTIME §3.2 acceptance #6 + #3 ingredients).
//!
//! Ignored by default — needs a live aigw with real presets:
//!   REAL_AIGW_URL=http://127.0.0.1:12321 cargo test --test real_stack -- --ignored
//!
//! Verifies against real processes: dep lifecycle (ensure_all no-op when
//! running), a full turn through the harness (metadata headers → real
//! preset), Q9 required/optional dep failure, and the two-session
//! drain-then-swap ping-pong (acceptance #3).

use std::sync::Arc;
use std::time::{Duration, Instant};

use angela::agent_loader::{AgentDef, ModelDep};
use angela::aigw::Aigw;
use angela::harness::{run_turn, TurnRequest};
use serde_json::Value;

fn dep(reference: &str) -> ModelDep {
    ModelDep {
        reference: reference.to_string(),
        fallbacks: Vec::new(),
        optional: false,
    }
}

fn opt_dep(reference: &str) -> ModelDep {
    ModelDep {
        reference: reference.to_string(),
        fallbacks: Vec::new(),
        optional: true,
    }
}

static SETUP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn setup() -> Option<(Arc<angela::serve::AppState>, Arc<Aigw>)> {
    let url = std::env::var("REAL_AIGW_URL").ok()?.trim().to_string();
    if url.is_empty() {
        return None;
    }
    let aigw = Aigw::new(url, None, "k".into());
    // Unique per test even when cargo runs tests in parallel threads in the
    // same millisecond (pid + nanos + thread id + atomic counter).
    let n = SETUP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "angela-real-{}-{}-{:?}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        std::thread::current().id(),
        n
    ));
    std::fs::create_dir_all(&dir).expect("app dir");
    let mut app = angela::serve::AppState::new(&dir, 0).expect("AppState::new");
    app.aigw = Some(aigw.clone());
    Some((Arc::new(app), aigw))
}

fn run_one(app: &Arc<angela::serve::AppState>, def: &AgentDef, text: &str) -> Vec<Value> {
    let req = TurnRequest {
        tab_id: "real1".into(),
        content: text.into(),
        agent: None,
        model: None,
        new_session: true,
        session_id: None,
        from: None,
        reply_to: None,
        direct_reply: false,
        direct_reply_to: None,
    };
    let mut events: Vec<Value> = Vec::new();
    let mut emit = |v: &Value| {
        events.push(v.clone());
        true
    };
    let res = run_turn(
        app, &app.store, &app.tabs, &app.rt, &app.project_root, &app.mcp,
        &app.cancels, &app.approvals, def, req, &mut emit,
    );
    assert!(res.is_ok(), "run_turn failed: {res:?}");
    events
}

/// Full turn against the real trio: completion served, turn ok.
#[test]
#[ignore]
fn real_turn_with_three_deps() {
    let Some((app, _)) = setup() else { return };
    let def = AgentDef {
        name: "browser".into(),
        model: "local:ternary-bonsai-2.5-q2-mtp".into(),
        models: vec![
            dep("local:ternary-bonsai-2.5-q2-mtp"),
            dep("local:paddleocr"),
            dep("local:liquid-450m"),
        ],
        ..Default::default()
    };
    let events = run_one(&app, &def, "What is 2+3? Answer with just the number.");
    let done = events
        .iter()
        .rev()
        .find(|e| e.get("type").and_then(Value::as_str) == Some("done"))
        .expect("done event");
    assert_eq!(
        done.get("ok"),
        Some(&serde_json::json!(true)),
        "done event: {done}"
    );
    let assistant = events
        .iter()
        .find(|e| e.pointer("/card/kind").and_then(Value::as_str) == Some("assistant"))
        .expect("assistant card");
    let text = assistant
        .pointer("/card/text")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(!text.trim().is_empty(), "empty assistant text");
    assert!(text.contains('5'), "expected 5 in: {text}");
}

/// Q9: required dep failure fails the turn; optional dep lets it continue.
#[test]
#[ignore]
fn real_q9_required_vs_optional() {
    let Some((app, _)) = setup() else { return };

    // Required bogus dep → turn fails with surfaced error.
    let bad = AgentDef {
        name: "badagent".into(),
        model: "local:ternary-bonsai-2.5-q2-mtp".into(),
        models: vec![dep("local:does-not-exist")],
        ..Default::default()
    };
    let req = TurnRequest {
        tab_id: "real2".into(),
        content: "hi".into(),
        agent: None,
        model: None,
        new_session: true,
        session_id: None,
        from: None,
        reply_to: None,
        direct_reply: false,
        direct_reply_to: None,
    };
    let mut events: Vec<Value> = Vec::new();
    let mut emit = |v: &Value| {
        events.push(v.clone());
        true
    };
    let res = run_turn(
        &app, &app.store, &app.tabs, &app.rt, &app.project_root, &app.mcp,
        &app.cancels, &app.approvals, &bad, req, &mut emit,
    );
    assert!(res.is_err(), "required dep failure should fail the turn");
    let err = res.unwrap_err().to_string();
    assert!(err.contains("does-not-exist"), "surfaced: {err}");

    // Same bogus dep but optional → turn continues.
    let ok_def = AgentDef {
        name: "okagent".into(),
        model: "local:ternary-bonsai-2.5-q2-mtp".into(),
        models: vec![
            dep("local:ternary-bonsai-2.5-q2-mtp"),
            opt_dep("local:does-not-exist"),
        ],
        ..Default::default()
    };
    let events = run_one(&app, &ok_def, "What is 3+4? Answer with just the number.");
    let done = events
        .iter()
        .rev()
        .find(|e| e.get("type").and_then(Value::as_str) == Some("done"))
        .expect("done event");
    assert_eq!(done.get("ok"), Some(&serde_json::json!(true)), "{done}");
    let warned = events.iter().any(|e| {
        e.pointer("/card/text")
            .and_then(Value::as_str)
            .is_some_and(|t| t.contains("does-not-exist"))
    });
    assert!(warned, "optional failure should be surfaced");
}

// (Keep-warm release on the real stack is the same code path as the
// fake-covered test with a 60 s grace instead of 1 s; exercised manually
// via the reaper logs, not automated here.)

// ---------------------------------------------------------------------------
// Acceptance #3: two sessions, two port-exclusive presets, interleaved turns.
// agent1 × N drains on its preset, then ONE swap, then agent2 × N — never
// per-turn ping-pong. Exercises queue_wait drain-then-swap + the retention
// gate on live processes (bonsai :1240 vs liquid-450m-b :1240).

fn wait_for(
    what: &str,
    timeout: Duration,
    mut cond: impl FnMut() -> bool,
) {
    let start = Instant::now();
    while !cond() {
        if start.elapsed() > timeout {
            panic!("timed out waiting for {what}");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn queued_agents(app: &Arc<angela::serve::AppState>) -> Vec<String> {
    app.store
        .queue_all()
        .iter()
        .filter_map(|r| r.get("agent").and_then(Value::as_str).map(str::to_string))
        .collect()
}

fn session_running(app: &Arc<angela::serve::AppState>, tab: &str) -> bool {
    let Some(entry) = app.tabs.get(tab) else {
        return false;
    };
    app.store
        .load(&entry.session_id)
        .and_then(|s| s.get("status").and_then(Value::as_str).map(str::to_string))
        == Some("running".to_string())
}

/// One blocking turn in a thread; returns this turn's assistant-card instants.
fn spawn_turn(
    app: Arc<angela::serve::AppState>,
    def: AgentDef,
    tab: &str,
    first: bool,
    text: &str,
) -> std::thread::JoinHandle<Vec<Instant>> {
    let app_c = app.clone();
    let def_c = def.clone();
    let tab_s = tab.to_string();
    let text_s = text.to_string();
    std::thread::spawn(move || {
        let req = TurnRequest {
            tab_id: tab_s,
            content: text_s,
            agent: None,
            model: None,
            new_session: first,
            session_id: None,
            from: None,
            reply_to: None,
            direct_reply: false,
            direct_reply_to: None,
        };
        let mut times = Vec::new();
        let mut emit = |v: &Value| {
            if v.pointer("/card/kind").and_then(Value::as_str) == Some("assistant") {
                times.push(Instant::now());
            }
            true
        };
        let res = run_turn(
            &app_c, &app_c.store, &app_c.tabs, &app_c.rt, &app_c.project_root,
            &app_c.mcp, &app_c.cancels, &app_c.approvals, &def_c, req, &mut emit,
        );
        assert!(res.is_ok(), "turn failed: {res:?}");
        assert!(!times.is_empty(), "no assistant card");
        times
    })
}

#[test]
#[ignore]
fn real_ping_pong_drain_then_swap() {
    let Some((app, aigw)) = setup() else { return };
    use std::time::Duration;

    // Baseline pending-op ids so the final assertion counts only this test's swap.
    let base_max_id = aigw
        .state()
        .and_then(|s| s.get("pending_swaps").cloned())
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|o| o.get("id").and_then(Value::as_u64))
        .max()
        .unwrap_or(0);
    // Starting state: bonsai up (no swap needed for A), -b down.
    if aigw.phase("liquid-450m-b").as_deref() == Some("running") {
        aigw.stop_preset("liquid-450m-b").expect("stop -b");
    }
    if aigw.phase("ternary-bonsai-2.5-q2-mtp").as_deref() != Some("running") {
        let (ok, errs) = aigw.ensure_all(&[dep("local:ternary-bonsai-2.5-q2-mtp")]);
        assert!(errs.is_empty(), "{errs:?}");
        assert!(!ok.is_empty());
    }

    let def_a = AgentDef {
        name: "ppA".into(),
        model: "local:ternary-bonsai-2.5-q2-mtp".into(),
        models: vec![dep("local:ternary-bonsai-2.5-q2-mtp")],
        ..Default::default()
    };
    let def_b = AgentDef {
        name: "ppB".into(),
        model: "local:liquid-450m-b".into(),
        models: vec![dep("local:liquid-450m-b")],
        // This preset's llama.cpp build rejects tool grammars (400) — run
        // tool-less so no grammar is sent. Mechanics under test (queue hold
        // + gate swap) don't involve tools.
        tools_enabled: Some(vec![]),
        ..Default::default()
    };

    // A1 runs; once it is running, queue A2 behind it, then B1+B2.
    let h_a1 = spawn_turn(app.clone(), def_a.clone(), "ppA", true, "Say A1.");
    wait_for("A1 running", Duration::from_secs(60), || {
        session_running(&app, "ppA")
    });
    let h_a2 = spawn_turn(app.clone(), def_a.clone(), "ppA", false, "Say A2.");
    wait_for("A2 queued", Duration::from_secs(30), || {
        queued_agents(&app).iter().any(|a| a == "ppA")
    });
    let h_b1 = spawn_turn(app.clone(), def_b.clone(), "ppB", true, "Say B1.");
    wait_for("B1 queued", Duration::from_secs(30), || {
        queued_agents(&app).iter().any(|a| a == "ppB")
    });
    // B1 must be HELD (swap-requiring) while any of A's work is queued and
    // bonsai still serves it. Once A's queue drains, B1 may legitimately
    // proceed (the swap then waits on the retention gate, not the queue).
    wait_for("B1 dequeued", Duration::from_secs(120), || {
        let rows = app.store.queue_all();
        let b1row = rows
            .iter()
            .find(|r| r.get("agent").and_then(Value::as_str) == Some("ppB"));
        let a_rows = rows
            .iter()
            .filter(|r| r.get("agent").and_then(Value::as_str) == Some("ppA"))
            .count();
        let bonsai_up = aigw.phase("ternary-bonsai-2.5-q2-mtp").as_deref() == Some("running");
        match b1row {
            Some(row) => {
                if a_rows > 0 && bonsai_up {
                    let reason = row
                        .get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    assert!(
                        reason.contains("another session"),
                        "B1 must hold drain-then-swap while A drains, reason was: {reason:?}"
                    );
                }
                false
            }
            None => true,
        }
    });
    let h_b2 = spawn_turn(app.clone(), def_b.clone(), "ppB", false, "Say B2.");

    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let a1 = h_a1.join().expect("A1");
        let a2 = h_a2.join().expect("A2");
        let b1 = h_b1.join().expect("B1");
        let b2 = h_b2.join().expect("B2");
        tx.send((a1, a2, b1, b2)).unwrap();
    });
    let (a1, a2, b1, b2) = rx
        .recv_timeout(Duration::from_secs(600))
        .expect("turns did not finish in 600s");
    let a_last = a1.into_iter().chain(a2).max().expect("A times");
    let b_first = b1.into_iter().chain(b2).min().expect("B times");
    assert!(
        a_last < b_first,
        "agent1's turns must all complete before agent2's first (drain-then-swap)"
    );

    // Exactly one NEW swap happened (bonsai → -b), never back.
    let swaps = aigw
        .state()
        .and_then(|s| s.get("pending_swaps").cloned())
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let new_swaps: Vec<_> = swaps
        .iter()
        .filter(|o| o.get("id").and_then(Value::as_u64).unwrap_or(0) > base_max_id)
        .collect();
    assert_eq!(new_swaps.len(), 1, "exactly one swap, got: {new_swaps:?}");
    let swaps = new_swaps;
    assert_eq!(
        swaps[0].get("target").and_then(Value::as_str),
        Some("liquid-450m-b"),
        "{swaps:?}"
    );
    assert_eq!(
        aigw.phase("liquid-450m-b").as_deref(),
        Some("running"),
        "-b serves at the end"
    );
}

// ---------------------------------------------------------------------------
// Exclusive presets: starting one evicts every other running preset (the
// qwen edge case — a VRAM-hungry LLM must unload the whole agent1 trio),
// and starting anything else while one runs swaps it out. liquid-450m-b
// stands in for qwen (exclusive: true in the test config).

#[test]
#[ignore]
fn real_exclusive_eviction() {
    let Some((_, aigw)) = setup() else { return };

    // Trio up (distinct ports — port logic alone would never displace).
    let trio = [
        dep("local:ternary-bonsai-2.5-q2-mtp"),
        dep("local:paddleocr"),
        dep("local:liquid-450m"),
    ];
    let (ok, errs) = aigw.ensure_all(&trio);
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(ok.len(), 3, "{ok:?}");

    // Angela sees the exclusive displacement even though no ports collide.
    assert!(
        aigw.would_displace(&["liquid-450m-b".to_string()]),
        "exclusive target with trio running must displace"
    );
    assert!(
        !aigw.would_displace(&["local-unknown-xyz".to_string()]),
        "unknown preset never displaces"
    );

    // Agent2's turn: the exclusive preset evicts the whole trio.
    let (ok, errs) = aigw.ensure_all(&[dep("local:liquid-450m-b")]);
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(ok, vec!["liquid-450m-b".to_string()]);
    for a in ["ternary-bonsai-2.5-q2-mtp", "paddleocr", "liquid-450m"] {
        assert_eq!(
            aigw.phase(a).as_deref(),
            Some("stopped"),
            "{a} should be evicted"
        );
    }
    assert_eq!(
        aigw.phase("liquid-450m-b").as_deref(),
        Some("running")
    );

    // Reverse: starting bonsai swaps the exclusive one back out.
    assert!(aigw.would_displace(&["local:ternary-bonsai-2.5-q2-mtp".to_string()]));
    let (ok, errs) = aigw.ensure_all(&[dep("local:ternary-bonsai-2.5-q2-mtp")]);
    assert!(errs.is_empty(), "{errs:?}");
    assert!(!ok.is_empty());
    assert_eq!(
        aigw.phase("liquid-450m-b").as_deref(),
        Some("stopped"),
        "-b should be swapped out"
    );
    assert_eq!(
        aigw.phase("ternary-bonsai-2.5-q2-mtp").as_deref(),
        Some("running")
    );

    // Restore the trio for subsequent work.
    let (ok, errs) = aigw.ensure_all(&trio);
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(ok.len(), 3);
}
