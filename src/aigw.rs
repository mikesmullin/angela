//! angela ↔ aigw gateway client (PLAN RUNTIME §3.1).
//!
//! When `AIGW_URL` is set, angela runs in **gateway mode**: completions are
//! routed through aigw with metadata headers (session/turn/agent/model
//! prefs), and local preset lifecycle — start, stop, turn notifications,
//! keep-warm reaping — is driven from here. Unset ⇒ legacy mode everywhere
//! (zero behavior change; agl config resolution stays in charge).
//!
//! Env:
//!   AIGW_URL      aigw base URL (e.g. `http://127.0.0.1:1234` or
//!                 `https://10.1.10.49:1234`). Unset ⇒ legacy mode.
//!   AIGW_CA_FILE  PEM CA for a self-signed aigw TLS cert; falls back to
//!                 `~/.config/aigw/ca.pem` when that file exists (the seed
//!                 copies it there).
//!   AIGW_API_KEY  Bearer key when the aigw peer requires one. Only sent for
//!                 https endpoints (agl's client refuses https without a
//!                 key); peers in aigw's `no_key_peers` waive it, so any
//!                 non-empty value works there.
//!
//! Threading: everything here uses `reqwest::blocking`. Every caller —
//! angela's HTTP handler threads and the reaper thread — is a plain std
//! thread, never a tokio worker context (reqwest::blocking panics in one;
//! HANDOFF challenge #11).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::agent_loader::ModelDep;

/// Health-wait budget for admin starts; mirrors aigw's own default
/// `health_timeout_secs` (600).
pub const DEP_BLOCK_SECS: u64 = 600;
/// Cap on waiting for a gate-timed swap to complete — aigw's default
/// `gate_timeout_secs` (600) plus margin.
const SWAP_WAIT_SECS: u64 = 660;
const REAPER_TICK: Duration = Duration::from_secs(5);
const STATE_TTL: Duration = Duration::from_secs(1);
const CATALOG_TTL: Duration = Duration::from_secs(60);

/// Build the gateway client from env; `None` when `AIGW_URL` is unset
/// (legacy mode).
pub fn from_env() -> Option<Arc<Aigw>> {
    let url = std::env::var("AIGW_URL").ok()?.trim().to_string();
    if url.is_empty() {
        return None;
    }
    let api_key = std::env::var("AIGW_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "aigw".to_string());
    Some(Aigw::new(url, ca_path(), api_key))
}

fn ca_path() -> Option<String> {
    let from_env = std::env::var("AIGW_CA_FILE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let path = from_env.or_else(|| {
        let home = std::env::var("HOME").ok()?;
        let p = std::path::Path::new(&home).join(".config/aigw/ca.pem");
        p.is_file().then(|| p.to_string_lossy().to_string())
    })?;
    Some(path)
}

/// Outcome of `POST /admin/presets/{alias}/start`.
pub enum StartOutcome {
    /// Up (or already up) and healthy.
    Running,
    /// Start implies swapping out a running preset; aigw queued it and will
    /// execute it when the retention gate opens.
    PendingSwap,
    /// Did not come up healthy within the block window.
    WaitTimeout,
    /// Start failed (spawn error, unknown preset, …).
    Failed(String),
}

struct DepRec {
    /// Turns (queued or active) that need this alias — PLAN Q8: refcount
    /// across active/queued turns.
    refs: i64,
    /// angela started this and has not stopped it (the local running set).
    started: bool,
    /// When refs dropped to 0 — the reaper's keep-warm baseline.
    last_unneeded: Option<Instant>,
}

struct Inner {
    deps: HashMap<String, DepRec>,
    state_at: Option<Instant>,
    state: Option<Value>,
    keep_warm: Duration,
    catalog_at: Option<Instant>,
    default_model: Option<String>,
}

pub struct Aigw {
    url: String,
    ca_file: Option<String>,
    api_key: String,
    client: reqwest::blocking::Client,
    inner: Mutex<Inner>,
}

impl Aigw {
    pub fn new(url: String, ca_file: Option<String>, api_key: String) -> Arc<Self> {
        let mut b = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(5));
        if let Some(path) = ca_file.as_deref() {
            if let Ok(pem) = std::fs::read(path) {
                if let Ok(ca) = reqwest::Certificate::from_pem(&pem) {
                    b = b.add_root_certificate(ca);
                }
            }
        }
        let me = Arc::new(Aigw {
            url: url.trim_end_matches('/').to_string(),
            ca_file,
            api_key,
            client: b.build().unwrap_or_default(),
            inner: Mutex::new(Inner {
                deps: HashMap::new(),
                state_at: None,
                state: None,
                keep_warm: Duration::from_secs(60),
                catalog_at: None,
                default_model: None,
            }),
        });
        // Keep-warm reaper: a dedicated std thread (a blocking loop is fine
        // there — PLAN §3.1.4).
        std::thread::Builder::new()
            .name("aigw-reaper".into())
            .spawn({
                let me = me.clone();
                move || loop {
                    std::thread::sleep(REAPER_TICK);
                    me.sweep();
                }
            })
            .ok();
        me
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn ca_file(&self) -> Option<&str> {
        self.ca_file.as_deref()
    }

    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    // -- HTTP helpers -------------------------------------------------------

    fn get_json(&self, path: &str) -> Option<Value> {
        let resp = self.client.get(format!("{}{}", self.url, path)).send().ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.json().ok()
    }

    fn error_message(v: &Value) -> String {
        v.pointer("/error/message")
            .and_then(Value::as_str)
            .or_else(|| v.get("message").and_then(Value::as_str))
            .unwrap_or("request failed")
            .to_string()
    }

    /// `GET /state`, TTL-cached (the drain-then-swap check ticks per 250 ms
    /// while an item is held). Also refreshes the keep-warm grace.
    pub fn state(&self) -> Option<Value> {
        {
            let inner = self.inner.lock().unwrap();
            if let (Some(at), Some(v)) = (inner.state_at, inner.state.as_ref()) {
                if at.elapsed() < STATE_TTL {
                    return Some(v.clone());
                }
            }
        }
        let v = self.get_json("/state")?;
        let keep_warm = v
            .pointer("/queue/keep_warm_secs")
            .and_then(Value::as_u64)
            .map(Duration::from_secs);
        {
            let mut inner = self.inner.lock().unwrap();
            inner.state = Some(v.clone());
            inner.state_at = Some(Instant::now());
            if let Some(kw) = keep_warm {
                inner.keep_warm = kw;
            }
        }
        Some(v)
    }

    /// Phase of a preset per `/state` (`running`, `starting`, `stopped`, …).
    pub fn phase(&self, alias: &str) -> Option<String> {
        let st = self.state()?;
        st.get("presets")
            .and_then(Value::as_array)
            .and_then(|ps| {
                ps.iter()
                    .find(|p| p.get("alias").and_then(Value::as_str) == Some(alias))
            })
            .and_then(|p| p.get("phase").and_then(Value::as_str).map(str::to_string))
    }

    /// True when angela started this preset and has not stopped it — the
    /// local running set drain-then-swap reasons about.
    pub fn is_ready(&self, alias: &str) -> bool {
        self.inner
            .lock()
            .unwrap()
            .deps
            .get(alias)
            .map(|r| r.started)
            .unwrap_or(false)
    }

    /// True when starting any of these aliases would displace a running
    /// preset: a same-port holder per `/state` (the config convention that
    /// makes VRAM-exclusive models mutually exclusive), an `exclusive`
    /// target with anything else running, or anything starting while an
    /// `exclusive` preset runs. Without a reachable `/state`, assume no
    /// displacement: the request path surfaces real errors anyway.
    pub fn would_displace(&self, aliases: &[String]) -> bool {
        let Some(st) = self.state() else { return false };
        let Some(presets) = st.get("presets").and_then(Value::as_array) else {
            return false;
        };
        let running: Vec<&Value> = presets
            .iter()
            .filter(|p| {
                matches!(
                    p.get("phase").and_then(Value::as_str).unwrap_or(""),
                    "running" | "starting"
                )
            })
            .collect();
        let others_running = |alias: &str| {
            running.iter().any(|p| {
                p.get("alias").and_then(Value::as_str) != Some(alias)
            })
        };
        let exclusive_running = |alias: &str| {
            running.iter().any(|p| {
                p.get("alias").and_then(Value::as_str) != Some(alias)
                    && p.get("exclusive").and_then(Value::as_bool) == Some(true)
            })
        };
        aliases.iter().any(|alias| {
            // Callers pass bare aliases (`fake2`); normalize full refs
            // (`local:fake2`) the same way.
            let alias = alias.strip_prefix("local:").unwrap_or(alias);
            let Some(mine) = presets.iter().find(|p| {
                p.get("alias").and_then(Value::as_str) == Some(alias)
            }) else {
                return false; // unknown preset — admin start surfaces the error
            };
            let phase = mine.get("phase").and_then(Value::as_str).unwrap_or("stopped");
            if matches!(phase, "running" | "starting") {
                return false; // already up — nothing to displace
            }
            if mine.get("exclusive").and_then(Value::as_bool) == Some(true)
                && others_running(alias)
            {
                return true; // exclusive target evicts everything running
            }
            if exclusive_running(alias) {
                return true; // an exclusive preset must be swapped out first
            }
            let Some(port) = mine.get("port").and_then(Value::as_u64) else {
                return false;
            };
            presets.iter().any(|p| {
                let phase = p.get("phase").and_then(Value::as_str).unwrap_or("");
                matches!(phase, "running" | "starting")
                    && p.get("alias").and_then(Value::as_str) != Some(alias)
                    && p.get("port").and_then(Value::as_u64) == Some(port)
            })
        })
    }

    // -- dependency lifecycle ----------------------------------------------

    /// Count this turn against the given aliases (call when an item is
    /// queued; PLAN Q8 — queued turns need their deps kept warm too).
    pub fn pin(&self, aliases: &[String]) {
        let mut inner = self.inner.lock().unwrap();
        for a in aliases {
            inner
                .deps
                .entry(a.clone())
                .or_insert(DepRec {
                    refs: 0,
                    started: false,
                    last_unneeded: None,
                })
                .refs += 1;
        }
    }

    fn release(&self, aliases: &[String]) {
        let mut inner = self.inner.lock().unwrap();
        for a in aliases {
            if let Some(rec) = inner.deps.get_mut(a) {
                rec.refs = rec.refs.saturating_sub(1);
                if rec.refs == 0 {
                    rec.last_unneeded = Some(Instant::now());
                }
            }
        }
    }

    /// Start every local dep (in parallel — each blocks on aigw's
    /// health-wait). Returns `(ok_aliases, errors)`; errors are
    /// `(alias, message)` and it is the caller's job to decide which fail
    /// the turn (Q9: required deps fail, `optional: true` deps surface and
    /// continue).
    pub fn ensure_all(&self, deps: &[ModelDep]) -> (Vec<String>, Vec<(String, String)>) {
        let locals: Vec<String> = deps.iter().filter_map(|d| d.local_alias()).collect();
        if locals.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let aigw: &Aigw = self;
        std::thread::scope(|s| {
            let handles: Vec<_> = locals
                .into_iter()
                .map(|alias| s.spawn(move || (alias.clone(), aigw.ensure_one(&alias))))
                .collect();
            let mut ok = Vec::new();
            let mut errs = Vec::new();
            for h in handles {
                match h.join() {
                    Ok((alias, Ok(()))) => ok.push(alias),
                    Ok((alias, Err(e))) => errs.push((alias, e)),
                    Err(_) => {}
                }
            }
            (ok, errs)
        })
    }

    fn unmark_started(&self, alias: &str) {
        if let Some(rec) = self.inner.lock().unwrap().deps.get_mut(alias) {
            rec.started = false;
        }
    }

    fn ensure_one(&self, alias: &str) -> Result<(), String> {
        if self.is_ready(alias) {
            match self.phase(alias).as_deref() {
                // Live and healthy (or coming up) — nothing to do.
                Some("running") | Some("starting") | None => return Ok(()),
                // Stale: the gateway evicted or lost it out from under us
                // (exclusive eviction, crash give-up, manual stop) — clear
                // the flag and start it now. `None` (unreachable `/state`)
                // trusts the local flag; the completion surfaces real errors.
                Some(_) => self.unmark_started(alias),
            }
        }
        match self.admin_start(alias, DEP_BLOCK_SECS)? {
            StartOutcome::Running => {
                self.mark_started(alias);
                Ok(())
            }
            StartOutcome::PendingSwap => {
                // Gate-timed swap: aigw queued it; it runs when the
                // retention gate opens. Wait for our preset to come up.
                let deadline = Instant::now() + Duration::from_secs(SWAP_WAIT_SECS);
                while Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1500));
                    if self.phase(alias).as_deref() == Some("running") {
                        self.mark_started(alias);
                        return Ok(());
                    }
                }
                Err(format!(
                    "preset `{alias}` swap did not complete within {SWAP_WAIT_SECS}s (retention gate)"
                ))
            }
            StartOutcome::WaitTimeout => Err(format!(
                "preset `{alias}` did not come up healthy within {DEP_BLOCK_SECS}s"
            )),
            StartOutcome::Failed(e) => Err(format!("preset `{alias}`: {e}")),
        }
    }

    fn mark_started(&self, alias: &str) {
        self.inner
            .lock()
            .unwrap()
            .deps
            .entry(alias.to_string())
            .or_insert(DepRec {
                refs: 0,
                started: false,
                last_unneeded: None,
            })
            .started = true;
    }

    fn admin_start(&self, alias: &str, block_secs: u64) -> Result<StartOutcome, String> {
        let url = format!("{}/admin/presets/{}/start?block_secs={}", self.url, alias, block_secs);
        let resp = self
            .client
            .post(&url)
            .send()
            .map_err(|e| format!("admin start: {e}"))?;
        let status = resp.status().as_u16();
        let v: Value = resp.json().unwrap_or_default();
        // Our own start/stop changed the preset phases — drop the cached
        // /state snapshot so the next swap check sees the new reality.
        self.invalidate_state();
        match (status, v.get("status").and_then(Value::as_str).unwrap_or("")) {
            (200, "running") => Ok(StartOutcome::Running),
            (202, "pending_swap") => Ok(StartOutcome::PendingSwap),
            (504, _) => Ok(StartOutcome::WaitTimeout),
            (s, _) if s >= 400 => Ok(StartOutcome::Failed(Self::error_message(&v))),
            _ => Ok(StartOutcome::Running),
        }
    }

    pub fn stop_preset(&self, alias: &str) -> Result<(), String> {
        let url = format!("{}/admin/presets/{}/stop", self.url, alias);
        let resp = self
            .client
            .post(&url)
            .send()
            .map_err(|e| format!("admin stop: {e}"))?;
        self.invalidate_state();
        if resp.status().is_success() {
            Ok(())
        } else {
            let v: Value = resp.json().unwrap_or_default();
            Err(Self::error_message(&v))
        }
    }

    fn invalidate_state(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.state = None;
        inner.state_at = None;
    }

    /// Turn start/end notification (PLAN Phase 3.13 / 4.18). `models` is
    /// the refs this turn may use — aigw's retention gate keeps presets
    /// listed by an active turn from being swapped out mid-turn.
    pub fn turn(
        &self,
        session: &str,
        turn: &str,
        phase: &str,
        models: &[String],
    ) -> Result<(), String> {
        let body = json!({ "session": session, "turn": turn, "phase": phase, "models": models });
        let resp = self
            .client
            .post(format!("{}/admin/turns", self.url))
            .json(&body)
            .send()
            .map_err(|e| format!("turn notify: {e}"))?;
        if resp.status().is_success() {
            Ok(())
        } else {
            let v: Value = resp.json().unwrap_or_default();
            Err(Self::error_message(&v))
        }
    }

    /// Tell aigw the session's work was cancelled, so it releases the in-flight
    /// slot now instead of when it next writes to a client that has gone away.
    pub fn abort(&self, session: &str, turn: Option<&str>) -> Result<usize, String> {
        let body = json!({ "session": session, "turn": turn });
        let resp = self
            .client
            .post(format!("{}/admin/abort", self.url))
            .json(&body)
            .send()
            .map_err(|e| format!("abort notify: {e}"))?;
        if !resp.status().is_success() {
            let v: Value = resp.json().unwrap_or_default();
            return Err(Self::error_message(&v));
        }
        let v: Value = resp.json().unwrap_or_default();
        Ok(v.get("released").and_then(Value::as_u64).unwrap_or(0) as usize)
    }

    /// Catalog default (`GET /v1/models`, the `default`-flagged entry),
    /// TTL-cached. `None` when aigw is unreachable.
    pub fn default_model(&self) -> Option<String> {
        {
            let inner = self.inner.lock().unwrap();
            if let (Some(at), Some(m)) = (inner.catalog_at, inner.default_model.as_ref()) {
                if at.elapsed() < CATALOG_TTL {
                    return Some(m.clone());
                }
            }
        }
        let v = self.get_json("/v1/models")?;
        let data = v.get("data").and_then(Value::as_array)?;
        let default = data
            .iter()
            .find(|e| e.get("default").and_then(Value::as_bool) == Some(true))
            .and_then(|e| e.get("id").and_then(Value::as_str))
            .or_else(|| {
                data.iter()
                    .find(|e| e.get("id").and_then(Value::as_str) == Some("default"))
                    .and_then(|e| e.get("root").and_then(Value::as_str))
            })
            .map(str::to_string)
            .filter(|s| !s.is_empty());
        if let Some(m) = default.clone() {
            let mut inner = self.inner.lock().unwrap();
            inner.catalog_at = Some(Instant::now());
            inner.default_model = Some(m);
        }
        default
    }

    /// Reaper step: stop presets angela started once they have been
    /// unneeded past the keep-warm grace (PLAN Q8: 60 s idle, published by
    /// aigw as `queue.keep_warm_secs`).
    /// One reaper step (the background thread runs this every
    /// `REAPER_TICK`); exposed so tests can drive it deterministically.
    pub fn sweep(&self) {
        let now = Instant::now();
        let keep_warm = self.inner.lock().unwrap().keep_warm;
        let mut due = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap();
            for (alias, rec) in inner.deps.iter_mut() {
                if rec.refs > 0 {
                    rec.last_unneeded = None;
                    continue;
                }
                if !rec.started {
                    continue;
                }
                match rec.last_unneeded {
                    None => rec.last_unneeded = Some(now),
                    Some(t) => {
                        if now.duration_since(t) > keep_warm {
                            due.push(alias.clone());
                        }
                    }
                }
            }
        }
        for alias in due {
            match self.stop_preset(&alias) {
                Ok(()) => {
                    self.inner.lock().unwrap().deps.remove(&alias);
                }
                Err(e) => eprintln!("angela: aigw reaper: stop {alias}: {e}"),
            }
        }
    }
}

/// Turn-scoped gateway bookkeeping. Pins the turn's dep aliases at queue
/// time and announces turns; on drop it ends every announced turn and
/// releases the pins, so every exit path (success, cancel, error, refusal)
/// unwinds cleanly. Group rounds pin the union once and announce each
/// participant's turn into the same scope.
pub struct TurnScope {
    aigw: Arc<Aigw>,
    dep_aliases: Vec<String>,
    turns: Vec<(String, String)>,
}

impl TurnScope {
    /// Pin `dep_aliases` against the queue and take the scope.
    pub fn pin(aigw: Arc<Aigw>, dep_aliases: Vec<String>) -> Self {
        aigw.pin(&dep_aliases);
        TurnScope {
            aigw,
            dep_aliases,
            turns: Vec::new(),
        }
    }

    /// Announce turn start; the matching end is sent when the scope drops.
    pub fn announce(&mut self, session: &str, turn: &str, models: &[String]) {
        if let Err(e) = self.aigw.turn(session, turn, "start", models) {
            eprintln!("angela: aigw turn start {session}/{turn}: {e}");
        }
        self.turns.push((session.to_string(), turn.to_string()));
    }
}

impl Drop for TurnScope {
    fn drop(&mut self) {
        for (session, turn) in self.turns.drain(..) {
            if let Err(e) = self.aigw.turn(&session, &turn, "end", &[]) {
                eprintln!("angela: aigw turn end {session}/{turn}: {e}");
            }
        }
        self.aigw.release(&self.dep_aliases);
    }
}