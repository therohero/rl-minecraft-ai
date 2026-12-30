//! Off-the-tick-loop inference.
//!
//! The old bridge `await`ed the HTTP round-trip to the policy server
//! *inside* the game-tick handler, so a slow model or a hiccuping network
//! stalled the whole client - no movement, no look, no reaction - for as
//! long as the request took. Here the request runs on its own Tokio task:
//!
//!   * every tick the handler drops the freshest [`Observation`] into a
//!     `watch` channel (overwriting any the worker hasn't picked up yet),
//!   * this worker loops: wait for a new observation, POST it, store the
//!     result in a shared cell,
//!   * the handler waits up to [`ANSWER_BUDGET`] for the answer to that very
//!     observation, as in training, where an action always belongs to the
//!     current state. Without the wait every action was one tick old, and the
//!     bot clicked twice because it hadn't seen its own first click yet.
//!
//! Net effect: the client acts every single 50 ms tick regardless of
//! inference latency. Only when the server is slower than the budget is the
//! action stale (which the tick handler tracks and warns about).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use env_logger::fmt::style::AnsiColor;
use log::{info, warn};
use serde::Serialize;
use tokio::sync::watch;

use crate::color::paint;
use crate::{Action, LstmState, Observation};

/// Everything one `/act` round-trip needs, snapshotted from `State` the
/// moment the tick's observation was built - live frame-stack history, a
/// no-op for a plain memoryless policy (see `Consts::frame_stack` in
/// `main.rs`). The carried LSTM state lives in `run_worker`, not here.
#[derive(Clone)]
pub(crate) struct ObsPacket {
    pub tick: u64,
    pub obs: Observation,
    /// Older frames, newest-first, length `0..=frame_stack-1` (fewer near
    /// the start of a life / just after a respawn - the server zero-pads
    /// the rest, mirroring `training/python/frame_stack.py::reset`).
    pub prev_frames: Vec<Observation>,
}

/// An action together with the tick whose observation produced it, so the
/// tick loop can tell how stale the decision it is about to apply is.
#[derive(Clone)]
pub(crate) struct Decision {
    pub obs_tick: u64,
    pub action: Action,
}

impl Decision {
    /// Whether this was decided knowing about the bot's click at tick
    /// `last_click` (`None`: no click yet). A tick's observation is built
    /// before that tick's click, so only a later one shows the sword recharging.
    pub fn knows_of_click(&self, last_click: Option<u64>) -> bool {
        last_click.is_none_or(|click| self.obs_tick > click)
    }
}

/// How long a tick waits for its own answer: half of the 50 ms, so a slow
/// server can't make the bot miss the next tick.
pub(crate) const ANSWER_BUDGET: Duration = Duration::from_millis(25);

/// Latest [`Decision`] from the inference worker, shared with the tick
/// handler. Cheap to clone (one `Arc`).
#[derive(Clone)]
pub(crate) struct ActionCell(Arc<watch::Sender<Option<Decision>>>);

impl Default for ActionCell {
    fn default() -> Self {
        ActionCell(Arc::new(watch::channel(None).0))
    }
}

impl ActionCell {
    /// The answer to tick `tick`'s observation, or after `budget` the newest
    /// older one (`None` before the first answer).
    pub async fn answer_to(&self, tick: u64, budget: Duration) -> Option<Decision> {
        let mut rx = self.0.subscribe();
        let answered = rx.wait_for(|d| d.as_ref().is_some_and(|d| d.obs_tick >= tick));
        // The borrow a success returns is dropped here, before the read below.
        let _ = tokio::time::timeout(budget, answered).await.map(|r| r.is_ok());
        self.0.borrow().clone()
    }
    fn store(&self, decision: Decision) {
        self.0.send_replace(Some(decision));
    }
}

/// The observation side of the channel - `None` before the first tick in a
/// loaded world.
pub(crate) type ObsSender = watch::Sender<Option<ObsPacket>>;
pub(crate) type ObsReceiver = watch::Receiver<Option<ObsPacket>>;

/// Runs until the observation channel closes (i.e. the client shut down).
///
/// For a recurrent (`--lstm`) policy, this loop is also where the carried
/// `(h, c)` state lives: it processes one observation at a time, in order,
/// so a plain local variable is enough - no extra synchronisation needed.
/// `episode_gen` is watched each iteration so the state gets zeroed at the
/// same point training does (see `State::episode_gen`'s doc comment); for
/// the default non-recurrent policy `lstm_state` just stays `None` and is
/// never sent.
pub(crate) async fn run_worker(
    http: reqwest::Client,
    act_url: Arc<String>,
    mut obs_rx: ObsReceiver,
    out: ActionCell,
    episode_gen: Arc<AtomicU64>,
) {
    let mut stats = RoundTripStats::new();
    let mut lstm_state: Option<LstmState> = None;
    let mut last_gen = episode_gen.load(Ordering::Relaxed);
    loop {
        if obs_rx.changed().await.is_err() {
            break; // every sender dropped - client is gone
        }
        let latest = obs_rx.borrow_and_update().clone();
        let Some(packet) = latest else {
            continue;
        };
        let tick = packet.tick;

        let gen = episode_gen.load(Ordering::Relaxed);
        if gen != last_gen {
            lstm_state = None;
            last_gen = gen;
        }

        let started = Instant::now();
        match fetch_action(&http, &act_url, &packet, lstm_state.clone()).await {
            Ok(action) => {
                stats.record(started.elapsed());
                // Carried into the next request whether or not this
                // checkpoint is recurrent - `None` stays `None`.
                lstm_state = action.lstm_state.clone();
                out.store(Decision { obs_tick: tick, action });
            }
            // Keep the last known state on a failed request (rather than
            // dropping to zeroed) and just retry with it next tick - same
            // "hold the last decision" spirit as the action itself below.
            Err(e) => warn!("inference request failed ({e}); holding last action"),
        }
    }
    info!("inference worker exiting (observation channel closed)");
}

/// Rolling summary of the `/act` round-trip so it's obvious whether the
/// HTTP+JSON bridge is actually a bottleneck (one 50 ms game tick is the
/// budget). Logged once every [`RoundTripStats::REPORT_EVERY`].
struct RoundTripStats {
    since_last_report: Instant,
    count: u32,
    sum: Duration,
    max: Duration,
    over_budget: u32,
}

impl RoundTripStats {
    const REPORT_EVERY: Duration = Duration::from_secs(30);
    /// A slower round-trip makes the bot act on an older decision.
    const BUDGET: Duration = ANSWER_BUDGET;

    fn new() -> Self {
        RoundTripStats {
            since_last_report: Instant::now(),
            count: 0,
            sum: Duration::ZERO,
            max: Duration::ZERO,
            over_budget: 0,
        }
    }

    fn record(&mut self, elapsed: Duration) {
        self.count += 1;
        self.sum += elapsed;
        self.max = self.max.max(elapsed);
        if elapsed > Self::BUDGET {
            self.over_budget += 1;
        }
        if self.since_last_report.elapsed() >= Self::REPORT_EVERY && self.count > 0 {
            let mean_ms = self.sum.as_secs_f64() * 1e3 / self.count as f64;
            let line = format!(
                "inference /act round-trip (last {}s): mean {:.1} ms, max {:.1} ms, {}/{} over {} ms",
                Self::REPORT_EVERY.as_secs(),
                mean_ms,
                self.max.as_secs_f64() * 1e3,
                self.over_budget,
                self.count,
                Self::BUDGET.as_millis(),
            );
            // Highlight when a meaningful fraction of ticks missed budget -
            // that's the signal the model server is falling behind.
            if self.over_budget * 5 >= self.count {
                info!("{}", paint(AnsiColor::Yellow, &line));
            } else {
                info!("{line}");
            }
            *self = RoundTripStats::new();
        }
    }
}

/// The `/act` request body: this tick's observation flattened at the top
/// level (unchanged from before frame-stacking/LSTM existed - a plain
/// memoryless policy's client is unaffected byte-for-byte), plus additive
/// optional fields a server that knows about them can use: `prev_frames`
/// (live frame stacking, omitted when empty) and, only when non-`None`, a
/// top-level `lstm_state` - matches `inference_server.py`'s contract (an
/// absent/`null` `lstm_state` there means "start from zeroed"). Generic
/// over the flattened type so the wire shape (flatten + skip-if-none) is
/// unit-testable without a real, ~40-field `Observation` (see `tests`
/// below); `fetch_action` always instantiates it as
/// `ActRequest<'_, Observation>`.
#[derive(Serialize)]
struct ActRequest<'a, O: Serialize> {
    #[serde(flatten)]
    obs: &'a O,
    #[serde(skip_serializing_if = "<[Observation]>::is_empty")]
    prev_frames: &'a [Observation],
    #[serde(skip_serializing_if = "Option::is_none")]
    lstm_state: Option<LstmState>,
}

async fn fetch_action(
    http: &reqwest::Client,
    act_url: &str,
    packet: &ObsPacket,
    lstm_state: Option<LstmState>,
) -> eyre::Result<Action> {
    let body = ActRequest { obs: &packet.obs, prev_frames: &packet.prev_frames, lstm_state };
    let action = http
        .post(act_url)
        .json(&body)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(action)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Serialize)]
    struct FakeObs {
        a: i32,
        b: bool,
    }

    #[test]
    fn act_request_omits_lstm_state_when_none() {
        let obs = FakeObs { a: 1, b: true };
        let req = ActRequest { obs: &obs, prev_frames: &[], lstm_state: None };
        let v = serde_json::to_value(&req).unwrap();
        // No `lstm_state` key at all - the non-recurrent wire shape must be
        // byte-for-byte what inference_server.py expected before lstm_state
        // existed.
        assert_eq!(v, serde_json::json!({"a": 1, "b": true}));
    }

    #[test]
    fn act_request_flattens_obs_and_includes_lstm_state_when_present() {
        // Exact in f32 (and so in the f64 JSON round-trip) - avoids a
        // binary-precision mismatch unrelated to what this test checks.
        let obs = FakeObs { a: 1, b: true };
        let state = LstmState { h: vec![0.5, 0.25], c: vec![-1.5, 2.0] };
        let req = ActRequest { obs: &obs, prev_frames: &[], lstm_state: Some(state) };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["a"], 1);
        assert_eq!(v["b"], true);
        assert_eq!(v["lstm_state"]["h"], serde_json::json!([0.5, 0.25]));
        assert_eq!(v["lstm_state"]["c"], serde_json::json!([-1.5, 2.0]));
    }

    fn decision(obs_tick: u64) -> Decision {
        Decision { obs_tick, action: serde_json::from_value(min_action_json()).unwrap() }
    }

    #[tokio::test]
    async fn a_tick_gets_the_answer_to_its_own_observation() {
        let cell = ActionCell::default();
        cell.store(decision(4));
        let worker = cell.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            worker.store(decision(5));
        });
        let got = cell.answer_to(5, Duration::from_secs(5)).await.unwrap();
        assert_eq!(got.obs_tick, 5);
    }

    #[tokio::test]
    async fn a_slow_server_leaves_the_last_answer() {
        let cell = ActionCell::default();
        let budget = Duration::from_millis(5);
        assert!(cell.answer_to(1, budget).await.is_none());
        cell.store(decision(1));
        assert_eq!(cell.answer_to(2, budget).await.unwrap().obs_tick, 1);
    }

    #[test]
    fn a_decision_from_before_the_last_click_does_not_know_of_it() {
        assert!(decision(7).knows_of_click(None));
        assert!(!decision(7).knows_of_click(Some(8)));
        assert!(!decision(7).knows_of_click(Some(7)));
        assert!(decision(8).knows_of_click(Some(7)));
    }

    fn min_action_json() -> serde_json::Value {
        serde_json::json!({
            "move_x": 0.0, "move_z": 0.0, "yaw_delta": 0.0, "pitch_delta": 0.0,
            "jump": false, "attack": false, "sprint": false
        })
    }

    #[test]
    fn action_deserializes_without_lstm_state() {
        let a: Action = serde_json::from_value(min_action_json()).unwrap();
        assert!(a.lstm_state.is_none());
    }

    #[test]
    fn action_deserializes_with_lstm_state() {
        let mut json = min_action_json();
        json["lstm_state"] = serde_json::json!({"h": [1.0, 2.0], "c": [3.0]});
        let a: Action = serde_json::from_value(json).unwrap();
        let state = a.lstm_state.expect("lstm_state should have parsed");
        assert_eq!(state.h, vec![1.0, 2.0]);
        assert_eq!(state.c, vec![3.0]);
    }
}
