//! Live bridge between a trained policy and a real Minecraft server.
//!
//! This connects an actual Minecraft client (via the `azalea` crate) to a
//! server. Every game tick the handler:
//!   1. builds the same observation dict the Python trainer used
//!      (`build_observation`; see python/features.py and
//!      sim/src/protocol.rs::Observation),
//!   2. hands it to an **async inference worker** (`mod inference`) that
//!      POSTs it to the local model server (azalea-bot/inference_server.py)
//!      off the tick loop, so a slow model never freezes the client,
//!   3. takes the worker's answer to it (the last one if it is late), runs it through the
//!      **client-side legality guard** (`mod guard`) - rotation rate limit,
//!      reach / line-of-sight / click-rate checks on attacks, hunger-gated
//!      sprint - and applies the result through Azalea's client API
//!      (`apply_action`).
//!
//! It never touches PyTorch directly - the seam is plain HTTP+JSON, so the
//! trained model can be swapped or retrained independently of this bot.
//!
//! Usage:
//!   cargo run --release -- [server] [username] [inference_url] [--auth offline|microsoft]
//!
//! Example:
//!   cargo run --release -- localhost:25565 TrainedBot http://127.0.0.1:8800/act
//!
//! `--auth offline` (the default) connects unauthenticated - offline/cracked
//! servers, and any server reached through a local ViaProxy (which does the
//! real upstream auth itself). `--auth microsoft` runs azalea's Microsoft
//! device-code flow (a code + URL is printed on first run) and caches the
//! token under `~/.minecraft/azalea-auth.json`, keyed by the `username`
//! argument; the in-game name then comes from the Microsoft profile.
//!
//! ## What the bot actually perceives
//!
//! Everything the client receives is read live: own HP / velocity / look /
//! absorption / on-fire / using-item / hunger / crouch state, the real
//! 9-slot hotbar and full inventory item counts, nearby players (best-effort
//! health, the shift-key-down bit, and each one's main-hand item from
//! `SetEquipment`), in-flight arrows, the block-top height under and around
//! the bot's feet (`self_slope_*`, others' `ground_height`), and a yaw-rotated
//! block-grid view scanned out of the loaded world, matching
//! `sim/src/blocks.rs::column_view` column-for-column.
//!
//! Four fields the 26.4.1 protocol doesn't hand a client as one ready-made
//! value are reconstructed in `mod tracker` from packets and from the bot's
//! own inputs: `self_hurt` (a 20-tick timer started by `HurtAnimation` /
//! `DamageEvent` for our entity), `self_shield_disabled` (from the
//! `Cooldown` packet naming the shield item), `self_bow_draw` (ticks holding
//! right-click with a bow) and `self_swap_lockout` (the modern input-order
//! post-swap lock-out the bot itself incurs). Other players' `eating` /
//! `held_ranged` come from their tracked main-hand item; friend/foe for the
//! `enemies` / `teammates` split is read from `SetPlayerTeam` (with no
//! scoreboard teams in play, everyone is a foe, as before).
//!
//! ## Legality guard (`mod guard`)
//!
//! The policy trained in a sim that is vanilla-*shaped*, not vanilla-*exact*,
//! so its raw output can be physically impossible for a real client: a
//! 170 deg/tick aim snap, an attack six blocks away or through a wall, a
//! machine-gun click rate, sprinting on an empty hunger bar, a mid-air jump.
//! A modern anticheat (GrimAC, Vulcan, Themis, ...) flags precisely those.
//! The guard rewrites every action to stay inside what a legit vanilla
//! client can do - rotation is rate-limited and low-pass smoothed, given a
//! sub-degree per-tick tremor and snapped to the vanilla mouse-sensitivity
//! grid (the rotation "GCD"); an attack only fires when a player hitbox is
//! genuinely under the crosshair (within reach, line of sight clear, aim
//! settled) at a randomised human click cadence; a mid-air jump is dropped;
//! the crouch toggle is debounced; sprint is dropped when it would be
//! illegal. Every limit has an `AZALEA_GUARD_*` env override;
//! `AZALEA_GUARD_DISABLE=1` passes the raw action through. It is geometry,
//! rate limiting and humanisation only - it never invents inputs, and it is
//! meant to keep an honest RL policy from *looking* like a cheat on servers
//! you are authorized to run, not to hide one.
//!
//! ## Async inference (`mod inference`)
//!
//! The HTTP round-trip to the model server runs on its own Tokio task, not
//! in the tick handler. Each tick publishes the freshest observation and
//! applies the latest action already available, so the client acts every
//! 50 ms tick no matter how slow inference is - the action is at most one
//! round-trip stale, which the handler tracks and warns about.
//!
//! IMPORTANT: this bot speaks exactly one Minecraft wire protocol - the one
//! `azalea` is pinned to in `Cargo.toml` (the `+mcX.Y.Z` build tag). It has
//! no built-in protocol translation. To reach a server on any other version,
//! run **ViaProxy** locally and point `--server` at it (`run_bot.sh` can
//! download and launch it for you - see `azalea-bot/README.md`); ViaProxy
//! translates between the two versions and handles the upstream
//! authentication, so the bot connects to it with `--auth offline`.
//! Connecting natively to a mismatched server fails like this: login
//! succeeds, the bot looks connected for a few seconds, then the server
//! drops it. The `Event::Disconnect` handler below logs the reason (and
//! azalea's bundled `AutoReconnectPlugin` retries every ~5 s, so you see the
//! disconnect on a loop rather than a silently frozen bot).
//!
//! `Cargo.toml` also builds azalea with `default-features = false` to drop
//! its `log` feature - otherwise azalea adds bevy's `LogPlugin`, which
//! fights this bot's own `env_logger` for the global logger and prints
//! "Could not set global logger as it is already set" on every startup.

mod color;
mod guard;
mod inference;
mod tracker;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::watch;

use azalea::core::direction::Direction;
use azalea::protocol::packets::game::s_player_action::Action as PlayerAction;
use azalea::interact::StartUseItemEvent;
use azalea::protocol::packets::game::s_interact::InteractionHand;
use azalea::protocol::packets::game::ServerboundPlayerAction;
use azalea::BlockPos;
use azalea::block::BlockState;
use azalea::block::fluid_state::FluidKind;
use azalea::entity::metadata::{
    AbstractArrow, AbstractEntityShiftKeyDown, AbstractLivingUsingItem, EndCrystal, EnderPearl, FallFlying, Health, OnFire,
    Player as PlayerMarker, PlayerAbsorption, SplashPotion, WindCharge,
};
use azalea::entity::{LocalEntity, Position};
use azalea::registry::data::Enchantment;
use azalea::registry::item::components::{ChargedProjectiles, Enchantments, PotionContents};
use azalea::inventory::operations::SwapClick;
use azalea::registry::item::ItemStackData;
use azalea::core::game_type::GameMode;
use azalea::local_player::TabList;
use azalea::mining::{MineProgress, StopMiningBlockEvent};
use azalea::physics::collision::BlockWithShape;
use azalea::player::GameProfileComponent;
use azalea::prelude::*;
use azalea::registry::builtin::{ItemKind, Potion};
use azalea::core::entity_id::MinecraftEntityId;
use azalea::{ClientBuilder, SprintDirection, WalkDirection};
use bevy_ecs::prelude::{Entity, With, Without};
use env_logger::fmt::style::AnsiColor;
use log::{info, warn};
use serde::{Deserialize, Serialize};

use color::paint;
use guard::{Guard, GuardConfig, SafeAction};
use inference::ActionCell;
use tracker::{Relation, Tracker};

/// Number of physical hotbar slots - mirrors `sim/src/kit.rs::HOTBAR_SLOTS`
/// and the policy's held-slot action head.
const HOTBAR_SLOTS: usize = 9;
/// Width of the `inventory` observation block - all `kit::Item`s except
/// `Empty` (`sim/src/kit.rs::ITEM_COUNT - 1`).
const INVENTORY_ITEMS: usize = 33;

/// Sim/normalisation constants the observation build needs. Defaults mirror
/// `SimConfig::default()`; the real values for the loaded policy are fetched
/// once from the inference server's `GET /spec` at startup (see `fetch_spec`).
#[derive(Clone, Copy, Debug)]
struct Consts {
    max_hp: f64,
    arena_radius: f64,
    match_time_seconds: f64,
    terrain_max_amplitude: f64,
    /// A diamond sword's vanilla attack-cooldown recharge (20 / 1.6 ticks).
    attack_recharge_ticks: f64,
    block_view_size: usize,
    max_observed_enemies: usize,
    max_observed_teammates: usize,
    max_observed_projectiles: usize,
    max_observed_crystals: usize,
    /// Combat-timing constants the bot needs to normalise the observation
    /// fields it now derives itself (see `mod tracker`), mirroring
    /// `sim/src/config.rs::CombatConfig`. Fetched from `spec.json`'s
    /// `combat_constants`.
    bow_max_draw_seconds: f64,
    axe_shield_disable_seconds: f64,
    swap_lockout_seconds: f64,
    hurt_invulnerability_seconds: f64,
    /// `Legacy` (free hotbar swaps) or `Modern` (each swap costs a one-tick
    /// attack/use lock-out). Only `Modern` makes `self_swap_lockout` ever
    /// non-zero.
    input_order: InputOrder,
    /// Observations fed to the policy = the last this-many frames
    /// concatenated (spec.json's `frame_stack`; 1 = memoryless). See
    /// `mod inference` and the `Event::Tick` handler for how the bot keeps
    /// that history and feeds it to `/act`.
    frame_stack: usize,
    /// `0` for the default memoryless MLP policy. `> 0` for an `--lstm`
    /// checkpoint: the width of the `(h, c)` state `mod inference` then
    /// carries between ticks and threads through every `/act` call (see
    /// `LstmState` and `inference::run_worker`). From `spec.json`'s
    /// `arch.lstm_hidden`.
    lstm_hidden: usize,
}

/// Mirrors `sim/src/config.rs::InputOrder` - which of the vanilla
/// hotbar/attack/use orderings the policy trained against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputOrder {
    Legacy,
    Modern,
}

impl Consts {
    /// Ticks of attack/use lock-out one hotbar swap costs: the modern
    /// input order rounds `swap_lockout_seconds` up to whole ticks, the
    /// legacy order pays nothing.
    fn swap_lockout_ticks(&self) -> u32 {
        match self.input_order {
            InputOrder::Modern => (self.swap_lockout_seconds / 0.05).ceil().max(1.0) as u32,
            InputOrder::Legacy => 0,
        }
    }
}

impl Default for Consts {
    fn default() -> Self {
        Consts {
            max_hp: 20.0,
            arena_radius: 12.0,
            match_time_seconds: 90.0,
            terrain_max_amplitude: 3.0,
            attack_recharge_ticks: 12.5,
            block_view_size: 5,
            max_observed_enemies: 3,
            max_observed_teammates: 2,
            max_observed_projectiles: 2,
            max_observed_crystals: 0,
            bow_max_draw_seconds: 1.0,
            axe_shield_disable_seconds: 5.0,
            swap_lockout_seconds: 0.05,
            hurt_invulnerability_seconds: 1.0,
            input_order: InputOrder::Legacy,
            frame_stack: 1,
            lstm_hidden: 0,
        }
    }
}

/// Partial view of `model/spec.json` (`azalea-bot/inference_server.py`
/// serves the whole file at `GET /spec`).
#[derive(Debug, Deserialize)]
struct Spec {
    #[serde(default)]
    sim_constants: SpecSimConstants,
    #[serde(default)]
    combat_constants: SpecCombatConstants,
    #[serde(default)]
    max_observed_enemies: Option<usize>,
    #[serde(default)]
    max_observed_teammates: Option<usize>,
    #[serde(default)]
    max_observed_projectiles: Option<usize>,
    #[serde(default)]
    max_observed_crystals: Option<usize>,
    #[serde(default)]
    block_view_size: Option<usize>,
    #[serde(default)]
    input_order: Option<String>,
    #[serde(default)]
    frame_stack: Option<usize>,
    #[serde(default)]
    arch: SpecArch,
}

#[derive(Debug, Default, Deserialize)]
struct SpecArch {
    #[serde(default)]
    lstm_hidden: usize,
}

#[derive(Debug, Default, Deserialize)]
struct SpecSimConstants {
    max_hp: Option<f64>,
    arena_radius: Option<f64>,
    match_time_seconds: Option<f64>,
    terrain_max_amplitude: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct SpecCombatConstants {
    bow_max_draw_seconds: Option<f64>,
    axe_shield_disable_seconds: Option<f64>,
    swap_lockout_seconds: Option<f64>,
    hurt_invulnerability_seconds: Option<f64>,
}

impl Spec {
    fn into_consts(self) -> Consts {
        let d = Consts::default();
        let s = self.sim_constants;
        let cc = self.combat_constants;
        Consts {
            max_hp: s.max_hp.unwrap_or(d.max_hp),
            arena_radius: s.arena_radius.unwrap_or(d.arena_radius),
            match_time_seconds: s.match_time_seconds.unwrap_or(d.match_time_seconds),
            terrain_max_amplitude: s.terrain_max_amplitude.unwrap_or(d.terrain_max_amplitude),
            attack_recharge_ticks: d.attack_recharge_ticks,
            block_view_size: self.block_view_size.unwrap_or(d.block_view_size),
            max_observed_enemies: self.max_observed_enemies.unwrap_or(d.max_observed_enemies),
            max_observed_teammates: self
                .max_observed_teammates
                .unwrap_or(d.max_observed_teammates),
            max_observed_projectiles: self
                .max_observed_projectiles
                .unwrap_or(d.max_observed_projectiles),
            max_observed_crystals: self.max_observed_crystals.unwrap_or(d.max_observed_crystals),
            bow_max_draw_seconds: cc.bow_max_draw_seconds.unwrap_or(d.bow_max_draw_seconds),
            axe_shield_disable_seconds: cc
                .axe_shield_disable_seconds
                .unwrap_or(d.axe_shield_disable_seconds),
            swap_lockout_seconds: cc.swap_lockout_seconds.unwrap_or(d.swap_lockout_seconds),
            hurt_invulnerability_seconds: cc
                .hurt_invulnerability_seconds
                .unwrap_or(d.hurt_invulnerability_seconds),
            input_order: match self.input_order.as_deref() {
                Some("modern") => InputOrder::Modern,
                _ => InputOrder::Legacy,
            },
            frame_stack: self.frame_stack.unwrap_or(d.frame_stack).max(1),
            lstm_hidden: self.arch.lstm_hidden,
        }
    }
}

/// How many ticks an applied action can lag its source observation before
/// the tick loop starts warning about inference falling behind.
const STALE_TICK_WARN: u64 = 8;

#[derive(Clone, Component)]
struct State {
    consts: Arc<Consts>,
    /// Azalea's `Client` doesn't expose a "current look direction" getter
    /// separate from what we last told it, so we track our own commanded
    /// yaw/pitch here (in radians, matching the training sim's convention)
    /// and update it every tick from the inference server's deltas.
    look: Arc<std::sync::Mutex<(f64, f64)>>,
    ticks: Arc<AtomicU64>,
    /// This tick's freshest observation, handed to the async inference
    /// worker (see `mod inference`).
    obs_tx: Arc<inference::ObsSender>,
    /// Latest action the worker has produced.
    action: ActionCell,
    /// Tick of the bot's last click, so a late decision can't click again.
    last_click: Arc<Mutex<Option<u64>>>,
    /// Client-side legality guard (see `mod guard`).
    guard: Arc<Mutex<Guard>>,
    /// Game state rebuilt from packets + the bot's own inputs (see
    /// `mod tracker`) - team membership, other players' held item, and the
    /// self-timers behind `self_hurt` / `self_shield_disabled` /
    /// `self_bow_draw` / `self_swap_lockout`.
    trk: Arc<Mutex<Tracker>>,
    /// This bot's own network entity id, learned on spawn - needed to tell
    /// its own hurt animation apart from everyone else's.
    my_id: Arc<Mutex<Option<MinecraftEntityId>>>,
    /// Tick of the last inventory-screen hotbar hotkey, so the policy can't
    /// strobe the inventory open and closed (see `apply_held_slot`).
    last_hotkey_tick: Arc<AtomicU64>,
    /// The last `consts.frame_stack - 1` observations (newest first),
    /// zero-padded server-side for the ticks before that much history
    /// exists. Cleared on respawn (`Event::Death`), mirroring the sim
    /// zeroing a slot's stack on every new episode. No-op when
    /// `consts.frame_stack <= 1`.
    frame_history: Arc<Mutex<VecDeque<Observation>>>,
    /// Whether `apply_action` currently has a `start_mining` in flight -
    /// tracked so it only fires `StopMiningBlockEvent` on the falling edge.
    /// That event's handler unconditionally unwraps the mine-target
    /// component, so sending it while nothing is being mined panics the ECS.
    is_mining: Arc<std::sync::atomic::AtomicBool>,
    /// Bumped on `Event::Death` - the closest thing this bot has to a
    /// training-side episode boundary. The inference worker (`mod
    /// inference`) watches this to zero its carried LSTM `(h, c)` state for
    /// a recurrent (`--lstm`) policy. A no-op for the default memoryless
    /// MLP policy.
    episode_gen: Arc<AtomicU64>,
}

impl Default for State {
    /// Azalea requires client state to implement `Default` (it's used
    /// internally when spawning entities before `set_state`'s value is
    /// applied); the real values always come from `set_state` in `main`.
    fn default() -> Self {
        State {
            consts: Arc::new(Consts::default()),
            look: Arc::new(std::sync::Mutex::new((0.0, 0.0))),
            ticks: Arc::new(AtomicU64::new(0)),
            obs_tx: Arc::new(watch::channel(None).0),
            action: ActionCell::default(),
            last_click: Arc::default(),
            guard: Arc::new(Mutex::new(Guard::new(GuardConfig::default()))),
            trk: Arc::new(Mutex::new(Tracker::new())),
            my_id: Arc::new(Mutex::new(None)),
            last_hotkey_tick: Arc::new(AtomicU64::new(0)),
            frame_history: Arc::new(Mutex::new(VecDeque::new())),
            is_mining: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            episode_gen: Arc::new(AtomicU64::new(0)),
        }
    }
}

/// Mirrors sim/src/protocol.rs::Action field-for-field.
#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct Action {
    pub move_x: f64,
    pub move_z: f64,
    pub yaw_delta: f64,
    pub pitch_delta: f64,
    pub jump: bool,
    pub attack: bool,
    pub sprint: bool,
    #[serde(default)]
    pub use_item: bool,
    #[serde(default)]
    pub sneak: bool,
    /// Held-slot action: `0..HOTBAR_SLOTS` selects that physical slot;
    /// `HOTBAR_SLOTS..HOTBAR_ACTION_DIM` hotkeys `kit::Item` id
    /// `(held_slot - HOTBAR_SLOTS)` into the selected slot (mirrors
    /// `sim/src/kit.rs::HOTBAR_ACTION_DIM`).
    #[serde(default)]
    pub held_slot: i64,
    /// Only present for a recurrent (`--lstm`) policy (`consts.lstm_hidden >
    /// 0`) - see `inference_server.py`'s module docstring. `mod inference`
    /// carries this straight into the next `/act` request's `lstm_state`
    /// and never reads its contents itself.
    #[serde(default)]
    pub lstm_state: Option<LstmState>,
}

/// An LSTM `(h, c)` state, opaque to this bot - it only ever round-trips it
/// between `/act` responses and the next `/act` request, zeroed (by
/// omitting it) at episode start. See `inference_server.py`'s `lstm_state`
/// wire contract.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct LstmState {
    h: Vec<f32>,
    c: Vec<f32>,
}

/// One nearby player block, mirroring `OtherPlayer` in sim/src/protocol.rs.
#[derive(Debug, Default, Clone, Serialize)]
struct OtherObs {
    present: bool,
    hp: f64,
    rel_x: f64,
    rel_y: f64,
    rel_z: f64,
    vel_x: f64,
    vel_y: f64,
    vel_z: f64,
    ground_height: f64,
    /// 1.0 if actively blocking (a raised shield within its frontal arc).
    blocking: f64,
    eating: f64,
    held_ranged: f64,
    sneaking: f64,
    /// Their 20-tick damage timer, like `self_hurt`.
    hurt: f64,
    held_mace: f64,
    held_spear: f64,
    /// Crystals, obsidian, anchors or glowstone in hand.
    held_explosive: f64,
    /// A totem in either hand.
    totem: f64,
    gliding: f64,
}

/// One observed in-flight arrow / bolt (see `ProjectileObs`).
#[derive(Debug, Default, Clone, Serialize)]
struct ProjectileObs {
    present: bool,
    rel_x: f64,
    rel_y: f64,
    rel_z: f64,
    vel_x: f64,
    vel_y: f64,
    vel_z: f64,
    /// 1 arrow, 2 splash potion, 3 ender pearl, 4 wind charge.
    kind: f64,
}

#[derive(Debug, Default, Clone, Serialize)]
struct CrystalObs {
    present: bool,
    rel_x: f64,
    rel_y: f64,
    rel_z: f64,
}

/// One yaw-rotated block-grid column: `[top_rel, water, lava, cobweb, obsidian, anchor]`,
/// matching `sim/src/protocol.rs::BlockColumnObs`. `top_rel` is already
/// normalised by `terrain_max_amplitude` (features.py passes it through).
#[derive(Debug, Default, Clone, Serialize)]
struct BlockColumnObs {
    top_rel: f64,
    water: f64,
    lava: f64,
    cobweb: f64,
    /// 1 if the top block is obsidian.
    obsidian: f64,
    /// (charge + 1) / 5 if the top block is a respawn anchor.
    anchor: f64,
}

/// Mirrors the fields python/features.py::observation_to_row expects (the
/// team-fight observation from sim/src/protocol.rs::Observation).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Observation {
    self_hp: f64,
    self_vel_x: f64,
    self_vel_y: f64,
    self_vel_z: f64,
    self_yaw: f64,
    self_pitch: f64,
    self_on_ground: bool,
    self_attack_cooldown: f64,
    /// The server's own view of this bot's connection latency (ms), the
    /// same value shown next to its name in the vanilla tab list.
    self_ping_ms: f64,
    self_shield: f64,
    /// 20-tick hurt-invulnerability timer, restarted by the `HurtAnimation`
    /// / `DamageEvent` packet for this bot's entity (see `mod tracker`).
    self_hurt: f64,
    self_dist_from_center: f64,
    self_held: f64,
    /// Food level 0..20 from the client's own hunger bar.
    self_food: f64,
    self_sneaking: f64,
    self_absorption: f64,
    self_eating: f64,
    /// Bow draw fraction, from the tick count the bot has held right-click
    /// with a bow in hand (`mod tracker`).
    self_bow_draw: f64,
    self_burning: f64,
    /// Shield lock-out fraction, from the `Cooldown` packet naming the
    /// shield item (`mod tracker`).
    self_shield_disabled: f64,
    /// Always 0: live heights are reported relative to the ground under the
    /// bot, because the sim's ground sits near y=0 and a real world's doesn't.
    /// The slopes are the block-top delta one block forward / to the left (+x).
    self_ground_height: f64,
    self_slope_forward: f64,
    self_slope_right: f64,
    self_arrows: f64,
    /// Currently selected physical hotbar slot.
    self_slot: f64,
    /// Post-swap attack/use lock-out fraction (modern input order only) -
    /// the bot counts down the ticks after each hotbar swap it makes.
    self_swap_lockout: f64,
    /// Block-break progress 0..1 (the sim's `uhc` pickaxe/axe mining) -
    /// azalea's own `MineProgress` component, driven by `apply_action`'s
    /// `bot.start_mining` calls (see `guard::resolve_mine_target`).
    self_mining: f64,
    /// 1 while the server counts us as sprinting (its speed bonus is on us), so a
    /// charged hit has sprint knockback; 0 after such a hit until the next W-tap.
    self_sprint_ready: f64,
    /// The `kit::Item` id in the off-hand.
    self_offhand: f64,
    /// Blocks fallen so far.
    self_fall_distance: f64,
    /// Item cooldowns left, 0..1.
    self_pearl_cooldown: f64,
    self_wind_cooldown: f64,
    self_crossbow_loaded: f64,
    self_elytra: f64,
    self_gliding: f64,
    self_head_cooldown: f64,
    /// One float per `effects::Effect` (Speed, Slowness, Strength, Weakness,
    /// Regeneration, Poison, InstantHealth, InstantDamage, FireResistance, SlowFalling):
    /// `amplifier + 1` while active, else 0. The two instant effects never
    /// persist so they're always 0.
    self_effects: Vec<f64>,
    /// Per-item counts (order = spec.json `inventory_items`).
    inventory: Vec<f64>,
    /// The `kit::Item` id in each physical hotbar slot (this server's kit).
    hotbar: Vec<f64>,
    /// Nearest living players split friend/foe by scoreboard team (see
    /// `mod tracker`); with no teams in play every other player is a foe.
    enemies: Vec<OtherObs>,
    teammates: Vec<OtherObs>,
    projectiles: Vec<ProjectileObs>,
    /// The nearest end crystals.
    crystals: Vec<CrystalObs>,
    block_view: Vec<BlockColumnObs>,
    time_left: f64,
    enemies_alive: f64,
    teammates_alive: f64,
}

/// How to authenticate with the server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuthMode {
    /// Unauthenticated - works on offline/cracked servers and against a
    /// local ViaProxy (which does the real auth upstream itself).
    Offline,
    /// Microsoft device-code login; the token is cached under
    /// `~/.minecraft/azalea-auth.json` keyed by the username argument.
    Microsoft,
}

impl std::fmt::Display for AuthMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AuthMode::Offline => "offline",
            AuthMode::Microsoft => "microsoft",
        })
    }
}

/// Parsed command line. Positional args are still accepted in the original
/// order (`<server> [username] [inference_url]`) so `run_bot.sh` keeps
/// working; `--server` / `--username` / `--inference-url` / `--auth`
/// override them by name.
struct Cli {
    server: String,
    username: String,
    inference_url: String,
    auth: AuthMode,
}

impl Cli {
    fn parse(args: impl Iterator<Item = String>) -> eyre::Result<Cli> {
        let mut server = None;
        let mut username = None;
        let mut inference_url = None;
        let mut auth = AuthMode::Offline;
        let mut positionals = Vec::new();

        let argv: Vec<String> = args.collect();
        let mut i = 0;
        while i < argv.len() {
            let arg = argv[i].clone();
            let mut value = || -> eyre::Result<String> {
                i += 1;
                argv.get(i)
                    .cloned()
                    .ok_or_else(|| eyre::eyre!("{arg} needs a value"))
            };
            match arg.as_str() {
                "--server" => server = Some(value()?),
                "--username" | "--user" => username = Some(value()?),
                "--inference-url" => inference_url = Some(value()?),
                "--auth" => {
                    auth = match value()?.as_str() {
                        "offline" => AuthMode::Offline,
                        "microsoft" | "msa" => AuthMode::Microsoft,
                        other => eyre::bail!("--auth must be 'offline' or 'microsoft', got '{other}'"),
                    }
                }
                "-h" | "--help" => {
                    println!(
                        "usage: azalea_bot [server] [username] [inference_url] \
                         [--auth offline|microsoft] [--server A] [--username N] [--inference-url U]\n\
                         \n\
                         For a server on a Minecraft version other than the one `azalea` is \
                         pinned to, run ViaProxy (see azalea-bot/README.md or run_bot.sh) and \
                         point --server at it."
                    );
                    std::process::exit(0);
                }
                s if s.starts_with("--") => eyre::bail!("unknown flag '{s}'"),
                _ => positionals.push(arg),
            }
            i += 1;
        }

        let mut pos = positionals.into_iter();
        Ok(Cli {
            server: server
                .or_else(|| pos.next())
                .unwrap_or_else(|| "localhost:25565".to_string()),
            username: username
                .or_else(|| pos.next())
                .unwrap_or_else(|| "TrainedBot".to_string()),
            inference_url: inference_url
                .or_else(|| pos.next())
                .unwrap_or_else(|| "http://127.0.0.1:8800/act".to_string()),
            auth,
        })
    }
}

#[tokio::main]
async fn main() -> eyre::Result<()> {
    color::init_logger();

    let cli = Cli::parse(std::env::args().skip(1))?;
    let server_address = cli.server;
    let bot_username = cli.username;
    let inference_url = cli.inference_url;

    info!(
        "{}",
        paint(
            AnsiColor::Cyan,
            &format!(
                "connecting to {server_address} as '{bot_username}' ({} auth), using inference server at {inference_url}",
                cli.auth
            ),
        )
    );

    // Inference runs off the tick loop now (see `mod inference`), so a slow
    // request no longer stalls the client - the timeout just caps how long
    // the worker waits before giving up and retrying next tick. Keep-alive
    // + TCP_NODELAY shave a few ms off every localhost round-trip.
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(250))
        .tcp_nodelay(true)
        .pool_idle_timeout(None)
        .build()?;

    let consts = fetch_spec(&http, &inference_url).await.unwrap_or_else(|e| {
        warn!("could not fetch /spec ({e}); using default sim constants - if you trained with a non-default config the live bot will normalise observations wrong");
        Consts::default()
    });
    info!("observation constants: {consts:?}");
    if consts.lstm_hidden > 0 {
        info!(
            "recurrent policy (lstm_hidden={}) - carrying LSTM state between ticks, reset on death",
            consts.lstm_hidden
        );
    }

    let guard_cfg = GuardConfig::from_env();
    info!("legality guard: {guard_cfg:?}");

    let (obs_tx, obs_rx) = watch::channel::<Option<inference::ObsPacket>>(None);
    let action = ActionCell::default();
    let act_url = Arc::new(inference_url);
    let episode_gen = Arc::new(AtomicU64::new(0));
    tokio::spawn(inference::run_worker(
        http.clone(),
        act_url.clone(),
        obs_rx,
        action.clone(),
        episode_gen.clone(),
    ));

    let state = State {
        consts: Arc::new(consts),
        look: Arc::new(std::sync::Mutex::new((0.0, 0.0))),
        ticks: Arc::new(AtomicU64::new(0)),
        obs_tx: Arc::new(obs_tx),
        action,
        last_click: Arc::default(),
        guard: Arc::new(std::sync::Mutex::new(Guard::new(guard_cfg))),
        trk: Arc::new(Mutex::new(Tracker::new())),
        my_id: Arc::new(Mutex::new(None)),
        last_hotkey_tick: Arc::new(AtomicU64::new(0)),
        frame_history: Arc::new(Mutex::new(VecDeque::new())),
        is_mining: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        episode_gen,
    };

    let account = match cli.auth {
        AuthMode::Offline => Account::offline(&bot_username),
        AuthMode::Microsoft => {
            info!(
                "authenticating with Microsoft (cache key '{bot_username}'); if this is the first \
                 time, a code + URL to open in a browser will be printed below"
            );
            Account::microsoft(&bot_username).await.map_err(|e| {
                eyre::eyre!(
                    "Microsoft auth failed: {e}. The cache key is the value passed as the username \
                     ('{bot_username}'); the account's in-game name is taken from the Microsoft \
                     profile, not that string."
                )
            })?
        }
    };

    let exit = ClientBuilder::new()
        .set_handler(handle)
        .set_state(state)
        .start(account, server_address.as_str())
        .await;
    info!("{}", paint(AnsiColor::Cyan, &format!("client exited: {exit:?}")));

    Ok(())
}

/// `GET {base}/spec` - `inference_url` is the `/act` endpoint, so swap the
/// last path segment.
async fn fetch_spec(http: &reqwest::Client, inference_url: &str) -> eyre::Result<Consts> {
    let spec_url = match inference_url.rsplit_once('/') {
        Some((base, _)) => format!("{base}/spec"),
        None => format!("{inference_url}/spec"),
    };
    let spec: Spec = http.get(&spec_url).send().await?.error_for_status()?.json().await?;
    Ok(spec.into_consts())
}

async fn handle(bot: Client, event: Event, state: State) -> eyre::Result<()> {
    match event {
        Event::Login => {
            info!("{}", paint(AnsiColor::Green, "logged in"));
        }
        Event::Spawn => {
            // The bot's own network entity id is only knowable once it's in
            // the world; the tracker needs it to tell its own hurt animation
            // from everyone else's.
            let id = bot.minecraft_id().ok();
            *state.my_id.lock().unwrap() = id;
            info!("{}", paint(AnsiColor::Green, &format!("spawned (entity id {id:?})")));
        }
        Event::Packet(packet) => {
            let my_name = bot.username();
            let my_id = *state.my_id.lock().unwrap();
            state.trk.lock().unwrap().on_packet(&packet, &my_name, my_id);
        }
        Event::Tick => {
            let tick = state.ticks.fetch_add(1, Ordering::Relaxed);

            // 1. publish this tick's observation for the async worker, along
            //    with whatever frame-stack history this
            //    policy needs (a no-op for a plain memoryless policy).
            let mut enemy = false;
            if let Some(observation) = build_observation(&bot, &state) {
                enemy = observation.enemies.first().is_some_and(|e| e.present);
                let prev_frames = if state.consts.frame_stack > 1 {
                    state.frame_history.lock().unwrap().iter().cloned().collect()
                } else {
                    Vec::new()
                };
                state.obs_tx.send_replace(Some(inference::ObsPacket {
                    tick,
                    obs: observation.clone(),
                    prev_frames,
                }));

                if state.consts.frame_stack > 1 {
                    let mut hist = state.frame_history.lock().unwrap();
                    hist.push_front(observation);
                    hist.truncate(state.consts.frame_stack - 1);
                }
            }

            // 2. apply the answer to it, or the last one if the server is too
            //    slow. Missing only before the first response.
            if let Some(decision) = state.action.answer_to(tick, inference::ANSWER_BUDGET).await {
                let staleness = tick.saturating_sub(decision.obs_tick);
                if staleness > STALE_TICK_WARN && tick.is_multiple_of(40) {
                    warn!(
                        "inference is {staleness} ticks behind - is the model server keeping up?"
                    );
                }
                let (_, _, _, _, held_id) = read_inventory(&bot);
                let held = Item::from_id(held_id);
                let pitch = state.look.lock().unwrap().1;
                let mut wanted = if enemy { decision.action.clone() } else { idle_action(pitch) };
                wanted.attack &= decision.knows_of_click(*state.last_click.lock().unwrap());
                let safe = state.guard.lock().unwrap().sanitize(
                    &bot,
                    &state,
                    &wanted,
                    held.is_mining_tool(),
                    held == Item::Bow,
                    matches!(
                        held,
                        Item::Bow | Item::Crossbow | Item::GoldenApple | Item::GoldenHead
                    ),
                );
                if safe.attack.is_some() {
                    *state.last_click.lock().unwrap() = Some(tick);
                }
                apply_action(&bot, &state, &safe, tick);
                if trace_enabled() {
                    trace_tick(&bot, tick, &safe);
                }
            }
        }
        Event::Death(_) => {
            // `AutoRespawnPlugin` (bundled by `ClientBuilder::new`) already
            // sends the respawn packet. What needs resetting is our own
            // tracked look state: after a respawn the server resets the
            // player's orientation, so the stale tracked yaw/pitch would
            // feed the policy a wrong `self_yaw`/`self_pitch` until the next
            // `set_direction` corrected it. The observation history / LSTM
            // state are reset the same way the sim zeroes a slot's stack on
            // every new episode - the pre-respawn context is meaningless now.
            *state.look.lock().unwrap() = (0.0, 0.0);
            state.guard.lock().unwrap().on_respawn();
            state.frame_history.lock().unwrap().clear();
            // Same episode boundary the sim zeros a recurrent policy's LSTM
            // state at (see `State::episode_gen`'s doc comment) - a no-op
            // for the default non-recurrent policy.
            state.episode_gen.fetch_add(1, Ordering::Relaxed);
            info!(
                "{}",
                paint(AnsiColor::Yellow, "died - respawning automatically, reset tracked look direction + LSTM state")
            );
        }
        Event::Disconnect(reason) => {
            // The server dropped us - a kick (anticheat, whitelist, a
            // protocol-version mismatch), a restart, or the socket dying.
            // azalea's bundled `AutoReconnectPlugin` will retry in ~5 s;
            // logging the reason here just stops the bot from going silently
            // frozen with no explanation (the failure mode the module doc
            // at the top of this file warns about).
            match reason {
                Some(text) => warn!("disconnected by the server: {text} - auto-reconnecting in ~5s"),
                None => warn!(
                    "disconnected from the server (no reason given - often a protocol/version \
                     mismatch or the socket dropping; see the note at the top of main.rs) - \
                     auto-reconnecting in ~5s"
                ),
            }
        }
        _ => {}
    }
    Ok(())
}

/// A copy of one of the bot's own components, `None` if it has none yet.
pub(crate) fn own_component<T: Component + Clone>(bot: &Client) -> Option<T> {
    component_of(bot, bot.entity)
}

/// A copy of one of `e`'s components. azalea hands out a guard that keeps its
/// whole ECS locked; a copy gives the lock back right away, so the caller can
/// go on to walk, look or attack without locking itself out.
pub(crate) fn component_of<T: Component + Clone>(bot: &Client, e: Entity) -> Option<T> {
    bot.get_entity_component::<T>(e).map(|c| T::clone(&c))
}

/// What `self_dist_from_center` reports: a live server has no arena centre, so
/// this is a typical mid-arena value from training rather than the distance to
/// the world origin.
const NEUTRAL_DIST_FROM_CENTER: f64 = 0.5;

/// Friction the sim (like vanilla) applies to horizontal speed after moving:
/// `physics.rs::GROUND_DRAG` / `AIR_DRAG`.
const GROUND_DRAG: f64 = 0.6 * 0.91;
const AIR_DRAG: f64 = 0.91;

/// The sim's velocity for a player who just moved `moved` blocks in one tick.
fn sim_velocity_from_movement(moved: azalea::Vec3, on_ground: bool) -> azalea::Vec3 {
    let drag = if on_ground { GROUND_DRAG } else { AIR_DRAG };
    azalea::Vec3::new(moved.x * drag, if on_ground { 0.0 } else { moved.y }, moved.z * drag)
}

/// The vertical speed the sim's observation reports, that of the last move
/// (`Player::observed_vel_y`). The client's own value already has gravity for the
/// next one (and reads -0.078 while standing still).
fn sim_vertical_velocity(vel_y: f64, on_ground: bool) -> f64 {
    if on_ground { 0.0 } else { vel_y / 0.98 + 0.08 }
}

fn build_observation(bot: &Client, state: &State) -> Option<Observation> {
    let c = *state.consts;
    let self_pos = azalea::Vec3::from(&own_component::<Position>(bot)?);
    let self_physics = own_component::<azalea::entity::Physics>(bot)?;
    let self_vel = self_physics.velocity;
    let self_on_ground = self_physics.on_ground();
    let (self_yaw, self_pitch) = *state.look.lock().unwrap();

    let using_item = own_component::<AbstractLivingUsingItem>(bot).map(|u| u.0).unwrap_or(false);
    let (inventory, hotbar, arrows, selected_slot, held_id) = read_inventory(bot);
    let held = Item::from_id(held_id);

    // Advance the derived-state timers once per tick, now that we know
    // whether a bow is being drawn (see `mod tracker`).
    let drawing_bow = using_item && held == Item::Bow;
    {
        let mut trk = state.trk.lock().unwrap();
        trk.advance(drawing_bow);
    }

    let (sin_y, cos_y) = self_yaw.sin_cos();
    let rot = |dx: f64, dz: f64| world_to_yaw_frame(dx, dz, sin_y, cos_y);
    let (self_vrx, self_vrz) = rot(self_vel.x, self_vel.z);

    // Terrain under and around the bot (sim convention: forward = (-sin, cos),
    // right = (cos, sin); `slope_sample_distance` defaults to 1.0 block).
    let self_ground = surface_y_at(bot, self_pos.x, self_pos.z, self_pos.y);
    let ground_forward = surface_y_at(bot, self_pos.x - sin_y, self_pos.z + cos_y, self_pos.y);
    let ground_right = surface_y_at(bot, self_pos.x + cos_y, self_pos.z + sin_y, self_pos.y);

    // Nearest players, split into foes and allies by scoreboard team (see
    // `mod tracker`; with no teams in play everyone is a foe). Each is
    // yaw-rotated into the bot's frame and its held item resolved from the
    // last `SetEquipment` we saw for it.
    let make_other = |p: &PlayerSnapshot| -> OtherObs {
        let (rx, rz) = rot(p.pos.x - self_pos.x, p.pos.z - self_pos.z);
        let (vrx, vrz) = rot(p.vel.x, p.vel.z);
        let mainhand = p
            .mc_id
            .and_then(|id| state.trk.lock().unwrap().mainhand_of(id))
            .map(Item::from_kind);
        let hurt = p.mc_id.map_or(0.0, |id| {
            state.trk.lock().unwrap().hurt_of(id, c.hurt_invulnerability_seconds)
        });
        let offhand = p
            .mc_id
            .and_then(|id| state.trk.lock().unwrap().offhand_of(id))
            .map(Item::from_kind);
        let is = |items: &[Item]| if mainhand.is_some_and(|m| items.contains(&m)) { 1.0 } else { 0.0 };
        let held_ranged = matches!(mainhand, Some(Item::Bow) | Some(Item::Crossbow));
        let eating = p.using_item && matches!(mainhand, Some(m) if m.is_food());
        // Sim `blocking` is a raised shield; the live signal is "hand active"
        // with a shield-ish item (or, for the shield-less sword kit, just
        // hand active - the mainhand is always a sword there).
        let blocking = p.using_item
            && mainhand.map(|m| m.is_shieldish()).unwrap_or(true);
        OtherObs {
            present: true,
            hp: p.hp,
            rel_x: rx,
            rel_y: p.pos.y - self_pos.y,
            rel_z: rz,
            vel_x: vrx,
            vel_y: p.vel.y,
            vel_z: vrz,
            ground_height: (surface_y_at(bot, p.pos.x, p.pos.z, p.pos.y) - self_ground)
                .clamp(-c.terrain_max_amplitude, c.terrain_max_amplitude),
            blocking: if blocking { 1.0 } else { 0.0 },
            eating: if eating { 1.0 } else { 0.0 },
            held_ranged: if held_ranged { 1.0 } else { 0.0 },
            sneaking: if p.sneaking { 1.0 } else { 0.0 },
            hurt,
            held_mace: is(&[Item::Mace, Item::BreachMace]),
            held_spear: is(&[Item::Spear]),
            held_explosive: is(&[Item::EndCrystal, Item::Obsidian, Item::RespawnAnchor, Item::Glowstone]),
            totem: is(&[Item::Totem]).max(if offhand == Some(Item::Totem) { 1.0 } else { 0.0 }),
            gliding: if p.gliding { 1.0 } else { 0.0 },
        }
    };

    let mut all_players = nearest_players(bot, state);
    {
        let mut trk = state.trk.lock().unwrap();
        trk.track_positions(all_players.iter().filter_map(|p| Some((p.mc_id?, p.pos))));
        for p in &mut all_players {
            if let Some(id) = p.mc_id {
                p.vel = sim_velocity_from_movement(trk.movement_of(id), p.on_ground);
            }
        }
    }
    let mut enemies: Vec<OtherObs> = all_players
        .iter()
        .filter(|p| p.relation == Relation::Enemy)
        .take(c.max_observed_enemies)
        .map(&make_other)
        .collect();
    let mut teammates: Vec<OtherObs> = all_players
        .iter()
        .filter(|p| p.relation == Relation::Teammate)
        .take(c.max_observed_teammates)
        .map(&make_other)
        .collect();
    let enemies_alive = enemies.len() as f64;
    let teammates_alive = teammates.len() as f64;
    enemies.resize_with(c.max_observed_enemies, OtherObs::default);
    teammates.resize_with(c.max_observed_teammates, OtherObs::default);

    let projectiles = nearest_projectiles(bot, self_pos, &rot, c.max_observed_projectiles);
    let block_view = block_column_view(bot, self_pos, self_yaw, c.block_view_size, c.terrain_max_amplitude);

    // The four fields the 26.4.1 protocol doesn't hand a client directly,
    // reconstructed by `mod tracker` (packets + the bot's own inputs).
    let (t_hurt, t_shield_disabled, t_bow_draw, t_swap_lockout, t_pearl, t_wind, t_head) = {
        let trk = state.trk.lock().unwrap();
        (
            trk.self_hurt(c.hurt_invulnerability_seconds),
            trk.self_shield_disabled(c.axe_shield_disable_seconds),
            trk.self_bow_draw(c.bow_max_draw_seconds),
            trk.self_swap_lockout(c.swap_lockout_seconds),
            trk.cooldown_left("minecraft:ender_pearl"),
            trk.cooldown_left("minecraft:wind_charge"),
            trk.cooldown_left("minecraft:player_head"),
        )
    };

    let worn = read_worn(bot);

    // Looked up first: it takes the same lock the tab list below holds.
    let my_uuid = bot.uuid();

    Some(Observation {
        self_hp: own_component::<Health>(bot)?.0 as f64,
        self_vel_x: self_vrx,
        self_vel_y: sim_vertical_velocity(self_vel.y, self_on_ground),
        self_vel_z: self_vrz,
        self_yaw,
        self_pitch,
        self_on_ground,
        self_attack_cooldown: (1.0
            - bot.attack_cooldown_remaining_ticks() as f64 / c.attack_recharge_ticks)
            .clamp(0.0, 1.0),
        self_ping_ms: bot
            .component::<TabList>()
            .ok()
            .and_then(|tab| tab.get(&my_uuid).map(|info| info.latency as f64))
            .unwrap_or(0.0),
        self_shield: if using_item && held.is_shieldish() { 1.0 } else { 0.0 },
        self_hurt: t_hurt,
        self_food: own_component::<azalea::local_player::Hunger>(bot).map(|h| h.food as f64).unwrap_or(20.0),
        self_sneaking: if bot.crouching() { 1.0 } else { 0.0 },
        self_dist_from_center: NEUTRAL_DIST_FROM_CENTER,
        self_held: held_id as f64,
        self_absorption: own_component::<PlayerAbsorption>(bot)
            .map(|a| a.0 as f64)
            .unwrap_or(0.0),
        self_eating: if using_item && held.is_food() { 1.0 } else { 0.0 },
        self_bow_draw: t_bow_draw,
        self_burning: if own_component::<OnFire>(bot).map(|f| f.0).unwrap_or(false) {
            1.0
        } else {
            0.0
        },
        self_shield_disabled: t_shield_disabled,
        self_ground_height: 0.0,
        self_slope_forward: ground_forward - self_ground,
        self_slope_right: ground_right - self_ground,
        self_arrows: arrows as f64,
        self_slot: selected_slot as f64,
        self_swap_lockout: t_swap_lockout,
        self_mining: own_component::<MineProgress>(bot).map(|p| p.0 as f64).unwrap_or(0.0),
        self_sprint_ready: if sprint_ready(bot) { 1.0 } else { 0.0 },
        self_offhand: worn.offhand.id() as f64,
        self_fall_distance: self_physics.fall_distance.max(0.0),
        self_pearl_cooldown: t_pearl,
        self_wind_cooldown: t_wind,
        self_head_cooldown: t_head,
        self_crossbow_loaded: if worn.crossbow_loaded { 1.0 } else { 0.0 },
        self_elytra: if worn.elytra { 1.0 } else { 0.0 },
        self_gliding: if own_component::<FallFlying>(bot).is_some_and(|f| f.0) { 1.0 } else { 0.0 },
        self_effects: read_effects(bot),
        inventory,
        hotbar,
        enemies,
        teammates,
        projectiles,
        crystals: nearest_crystals(bot, self_pos, &rot, c.max_observed_crystals),
        block_view,
        time_left: c.match_time_seconds,
        enemies_alive,
        teammates_alive,
    })
}

/// The `kit::Item` ids from sim/src/kit.rs - used for `self_held`, the
/// `hotbar` layout block and the per-item `inventory` counts. Order is
/// load-bearing (it's the on-wire id).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Empty = 0,
    Sword = 1,
    Axe = 2,
    Pickaxe = 3,
    Bow = 4,
    Crossbow = 5,
    Planks = 6,
    Cobweb = 7,
    WaterBucket = 8,
    LavaBucket = 9,
    GoldenApple = 10,
    GoldenHead = 11,
    SplashHealing = 12,
    SplashHarming = 13,
    SplashPoison = 14,
    SplashSpeed = 15,
    SplashStrength = 16,
    SplashFireResistance = 17,
    Mace = 18,
    BreachMace = 19,
    Spear = 20,
    WindCharge = 21,
    EnderPearl = 22,
    Totem = 23,
    EndCrystal = 24,
    Obsidian = 25,
    RespawnAnchor = 26,
    Glowstone = 27,
    Steak = 28,
    Shield = 29,
    Elytra = 30,
    FireworkRocket = 31,
    /// A sword with Knockback.
    KnockbackSword = 32,
    SplashRegeneration = 33,
}

/// Every item in id order, the inverse of `Item::id`.
const ITEMS: [Item; INVENTORY_ITEMS + 1] = [
    Item::Empty,
    Item::Sword,
    Item::Axe,
    Item::Pickaxe,
    Item::Bow,
    Item::Crossbow,
    Item::Planks,
    Item::Cobweb,
    Item::WaterBucket,
    Item::LavaBucket,
    Item::GoldenApple,
    Item::GoldenHead,
    Item::SplashHealing,
    Item::SplashHarming,
    Item::SplashPoison,
    Item::SplashSpeed,
    Item::SplashStrength,
    Item::SplashFireResistance,
    Item::Mace,
    Item::BreachMace,
    Item::Spear,
    Item::WindCharge,
    Item::EnderPearl,
    Item::Totem,
    Item::EndCrystal,
    Item::Obsidian,
    Item::RespawnAnchor,
    Item::Glowstone,
    Item::Steak,
    Item::Shield,
    Item::Elytra,
    Item::FireworkRocket,
    Item::KnockbackSword,
    Item::SplashRegeneration,
];

impl Item {
    fn from_id(id: usize) -> Item {
        ITEMS.get(id).copied().unwrap_or(Item::Empty)
    }

    /// Maps a live Minecraft item to the training kit's item id, or `Empty`
    /// for anything the kit doesn't model.
    fn from_kind(kind: ItemKind) -> Item {
        match kind {
            ItemKind::WoodenSword
            | ItemKind::StoneSword
            | ItemKind::GoldenSword
            | ItemKind::IronSword
            | ItemKind::DiamondSword
            | ItemKind::NetheriteSword => Item::Sword,
            ItemKind::WoodenAxe
            | ItemKind::StoneAxe
            | ItemKind::GoldenAxe
            | ItemKind::IronAxe
            | ItemKind::DiamondAxe
            | ItemKind::NetheriteAxe => Item::Axe,
            ItemKind::WoodenPickaxe
            | ItemKind::StonePickaxe
            | ItemKind::GoldenPickaxe
            | ItemKind::IronPickaxe
            | ItemKind::DiamondPickaxe
            | ItemKind::NetheritePickaxe => Item::Pickaxe,
            ItemKind::Bow => Item::Bow,
            ItemKind::Crossbow => Item::Crossbow,
            ItemKind::OakPlanks
            | ItemKind::SprucePlanks
            | ItemKind::BirchPlanks
            | ItemKind::JunglePlanks
            | ItemKind::AcaciaPlanks
            | ItemKind::DarkOakPlanks
            | ItemKind::MangrovePlanks
            | ItemKind::CherryPlanks
            | ItemKind::CrimsonPlanks
            | ItemKind::WarpedPlanks => Item::Planks,
            ItemKind::Cobweb => Item::Cobweb,
            ItemKind::WaterBucket => Item::WaterBucket,
            ItemKind::LavaBucket => Item::LavaBucket,
            ItemKind::GoldenApple => Item::GoldenApple,
            // UHC servers make golden heads out of player heads.
            ItemKind::EnchantedGoldenApple | ItemKind::PlayerHead => Item::GoldenHead,
            ItemKind::Mace => Item::Mace,
            ItemKind::WoodenSpear
            | ItemKind::StoneSpear
            | ItemKind::CopperSpear
            | ItemKind::IronSpear
            | ItemKind::GoldenSpear
            | ItemKind::DiamondSpear
            | ItemKind::NetheriteSpear => Item::Spear,
            ItemKind::WindCharge => Item::WindCharge,
            ItemKind::EnderPearl => Item::EnderPearl,
            ItemKind::TotemOfUndying => Item::Totem,
            ItemKind::EndCrystal => Item::EndCrystal,
            ItemKind::Obsidian => Item::Obsidian,
            ItemKind::RespawnAnchor => Item::RespawnAnchor,
            ItemKind::Glowstone => Item::Glowstone,
            ItemKind::CookedBeef => Item::Steak,
            ItemKind::Shield => Item::Shield,
            ItemKind::Elytra => Item::Elytra,
            ItemKind::FireworkRocket => Item::FireworkRocket,
            _ => Item::Empty,
        }
    }

    /// Like [`Item::from_kind`], but tells the two maces and the two swords
    /// apart by their enchantments, and for a splash potion also reads the
    /// `PotionContents` data component to tell the brewed contents the
    /// kit models apart - `ItemKind` alone is the same generic
    /// `minecraft:splash_potion` for all of them since 1.20.5's item
    /// components. Any other potion (water, awkward, night vision, ...) -
    /// not in the kit - maps to `Empty`, same as `from_kind` would.
    fn from_stack(kind: ItemKind, data: &ItemStackData) -> Item {
        let has = |enchantment: Enchantment| {
            data.get_component::<Enchantments>().is_some_and(|e| e.levels.contains_key(&enchantment))
        };
        if kind != ItemKind::SplashPotion {
            return match Item::from_kind(kind) {
                Item::Mace if has(Enchantment::Breach) => Item::BreachMace,
                Item::Sword if has(Enchantment::Knockback) => Item::KnockbackSword,
                item => item,
            };
        }
        data.get_component::<PotionContents>()
            .and_then(|pc| pc.potion)
            .map(Item::from_potion)
            .unwrap_or(Item::Empty)
    }

    /// Maps a brewed `Potion` to the kit's splash-potion item, or `Empty`
    /// for one the kit doesn't model. `Strong`/`Long` variants (the sim only
    /// has one strength/duration per effect) collapse onto the same id.
    fn from_potion(p: Potion) -> Item {
        match p {
            Potion::Healing | Potion::StrongHealing => Item::SplashHealing,
            Potion::Harming | Potion::StrongHarming => Item::SplashHarming,
            Potion::Poison | Potion::LongPoison | Potion::StrongPoison => Item::SplashPoison,
            Potion::Swiftness | Potion::LongSwiftness | Potion::StrongSwiftness => Item::SplashSpeed,
            Potion::Strength | Potion::LongStrength | Potion::StrongStrength => Item::SplashStrength,
            Potion::FireResistance | Potion::LongFireResistance => Item::SplashFireResistance,
            Potion::Regeneration | Potion::LongRegeneration | Potion::StrongRegeneration => Item::SplashRegeneration,
            _ => Item::Empty,
        }
    }

    fn id(self) -> usize {
        self as usize
    }

    /// Whether right-clicking does something with it. Mirrors the sim's `item_to_use`.
    fn has_use(self) -> bool {
        !matches!(
            self,
            Item::Empty | Item::Sword | Item::KnockbackSword | Item::Axe | Item::Pickaxe | Item::Mace | Item::BreachMace | Item::Totem
        )
    }

    fn is_splash_potion(self) -> bool {
        (Item::SplashHealing.id()..=Item::SplashFireResistance.id()).contains(&self.id()) || self == Item::SplashRegeneration
    }

    fn is_food(self) -> bool {
        matches!(self, Item::GoldenApple | Item::GoldenHead | Item::Steak)
    }

    /// A held item whose right-click raises a guard. Which hand is in use isn't
    /// known, so "holding a sword and right-clicking" is the closest live signal
    /// for a shield raised in the off-hand.
    fn is_shieldish(self) -> bool {
        matches!(self, Item::Sword | Item::KnockbackSword | Item::Axe | Item::Empty | Item::Shield)
    }

    /// Holding this can mine a placed block (`uhc` kit) - see
    /// `guard::resolve_mine_target` / `is_minable_placed_block`.
    fn is_mining_tool(self) -> bool {
        matches!(self, Item::Pickaxe | Item::Axe)
    }
}

/// Whether `bs` is one of the block types the `uhc` kit can itself place
/// (a plank variant, or cobweb) - the only blocks live mining ever targets.
/// Deliberately narrower than "anything with a pickaxe/axe mine time": a
/// live server's terrain and builds are real, and mining arbitrary world
/// blocks the kit never placed would be indistinguishable from griefing,
/// unlike the sim's closed arena where every minable block came from a
/// player's own hand.
pub(crate) fn is_minable_placed_block(bs: BlockState) -> bool {
    matches!(
        bs.to_trait().id(),
        "cobweb"
            | "oak_planks"
            | "spruce_planks"
            | "birch_planks"
            | "jungle_planks"
            | "acacia_planks"
            | "dark_oak_planks"
            | "mangrove_planks"
            | "cherry_planks"
            | "bamboo_planks"
            | "crimson_planks"
            | "warped_planks"
    )
}

fn is_arrow_item(kind: ItemKind) -> bool {
    matches!(kind, ItemKind::Arrow | ItemKind::SpectralArrow | ItemKind::TippedArrow)
}

/// The server takes the sprint's speed bonus away after a sprint hit, and only
/// a new sprint (a W-tap) brings it back.
fn sprint_ready(bot: &Client) -> bool {
    let bonus = azalea::entity::attributes::sprinting_modifier().id;
    own_component::<azalea::entity::Attributes>(bot)
        .is_some_and(|mut a| a.movement_speed.remove(&bonus).is_some())
}

/// The `self_effects` block: `amplifier + 1` per `effects::Effect` in order
/// (Speed, Slowness, Strength, Weakness, Regeneration, Poison, InstantHealth,
/// InstantDamage, FireResistance, SlowFalling), else 0. Instant effects never persist.
fn read_effects(bot: &Client) -> Vec<f64> {
    use azalea::registry::builtin::MobEffect;
    let active = own_component::<azalea::entity::ActiveEffects>(bot);
    let lvl = |e: MobEffect| -> f64 {
        active
            .as_ref()
            .and_then(|a| a.get_level(e))
            .map_or(0.0, |amp| amp as f64 + 1.0)
    };
    vec![
        lvl(MobEffect::Speed),
        lvl(MobEffect::Slowness),
        lvl(MobEffect::Strength),
        lvl(MobEffect::Weakness),
        lvl(MobEffect::Regeneration),
        lvl(MobEffect::Poison),
        0.0, // instant_health
        0.0, // instant_damage
        lvl(MobEffect::FireResistance),
        lvl(MobEffect::SlowFalling),
    ]
}

/// What the bot wears or holds outside the hotbar counts.
struct Worn {
    offhand: Item,
    elytra: bool,
    /// Whether the crossbow in either hand is loaded.
    crossbow_loaded: bool,
}

fn read_worn(bot: &Client) -> Worn {
    let none = Worn { offhand: Item::Empty, elytra: false, crossbow_loaded: false };
    let Ok(inv) = bot.component::<azalea::entity::inventory::Inventory>() else { return none };
    let azalea::inventory::Menu::Player(menu) = &*inv.inventory_menu else { return none };
    let hotbar = *inv.inventory_menu.hotbar_slots_range().start() + inv.selected_hotbar_slot as usize;
    let held = inv.inventory_menu.slot(hotbar);
    let loaded = |s: &azalea::registry::item::ItemStack| {
        s.kind() == ItemKind::Crossbow
            && s.get_component::<ChargedProjectiles>().is_some_and(|c| !c.items.is_empty())
    };
    Worn {
        offhand: menu.offhand.as_present().map_or(Item::Empty, |d| Item::from_stack(d.kind, d)),
        elytra: menu.armor[1].kind() == ItemKind::Elytra,
        crossbow_loaded: loaded(&menu.offhand) || held.is_some_and(loaded),
    }
}

/// Reads the live inventory: `(inventory counts, hotbar layout[9],
/// total arrows, selected slot, held item id)`.
fn read_inventory(bot: &Client) -> (Vec<f64>, Vec<f64>, u32, usize, usize) {
    let mut counts = vec![0.0f64; INVENTORY_ITEMS];
    let mut hotbar = vec![0.0f64; HOTBAR_SLOTS];
    let mut arrows = 0u32;

    let inv = match bot.component::<azalea::entity::inventory::Inventory>() {
        Ok(inv) => inv,
        Err(_) => return (counts, hotbar, 0, 0, 0),
    };
    let menu = &inv.inventory_menu;
    let selected = inv.selected_hotbar_slot as usize;

    // Whole-inventory pass: per-kit item counts + arrows. `Item::from_stack`
    // (not `from_kind`) so a splash potion's brewed contents - all the same
    // generic `ItemKind::SplashPotion` since 1.20.5's item components - are
    // told apart via its `PotionContents` data.
    for slot in menu.slots() {
        if let Some(d) = slot.as_present() {
            if is_arrow_item(d.kind) {
                arrows += d.count.max(0) as u32;
            }
            let item = Item::from_stack(d.kind, d);
            if item != Item::Empty {
                let idx = item.id() - 1; // inventory block omits `Empty`
                if idx < counts.len() {
                    counts[idx] += d.count.max(0) as f64;
                }
            }
        }
    }

    // Hotbar layout + which item is in the selected slot.
    let hotbar_range = menu.hotbar_slots_range();
    let mut held_id = 0usize;
    for (i, menu_slot) in hotbar_range.clone().enumerate() {
        if i >= HOTBAR_SLOTS {
            break;
        }
        let item = menu
            .slot(menu_slot)
            .and_then(|s| s.as_present())
            .map(|d| Item::from_stack(d.kind, d))
            .unwrap_or(Item::Empty);
        hotbar[i] = item.id() as f64;
        if i == selected {
            held_id = item.id();
        }
    }

    (counts, hotbar, arrows, selected.min(HOTBAR_SLOTS - 1), held_id)
}

/// The y of the topmost full-collision block at or below `(x, z)` near
/// `feet_y` - the sim's `support_y` (its terrain observation fields are
/// integer block tops now, so match that here rather than reporting 0).
fn surface_y_at(bot: &Client, x: f64, z: f64, feet_y: f64) -> f64 {
    let Ok(world) = bot.world() else { return feet_y.floor() - 8.0 };
    let world = world.read();
    let (bx, bz) = (x.floor() as i32, z.floor() as i32);
    let fy = feet_y.floor() as i32;
    for y in (fy - 8..=fy + 4).rev() {
        let bs = world
            .get_block_state(BlockPos::new(bx, y, bz))
            .unwrap_or(BlockState::AIR);
        if bs.is_collision_shape_full() {
            return (y + 1) as f64;
        }
    }
    (fy - 8) as f64
}

/// Nearest other players, nearest first, each tagged friend/foe by
/// scoreboard team (see `mod tracker`). azalea does receive `Health`
/// metadata for tracked entities on many servers, but it defaults to full
/// until the first update - treat it as best-effort. `sneaking` is the
/// entity's shift-key-down metadata bit; `using_item` is the broadcast
/// "hand active" bit.
fn nearest_players(bot: &Client, state: &State) -> Vec<PlayerSnapshot> {
    bot.nearest_entity_ids_by::<&Position, (With<PlayerMarker>, Without<LocalEntity>)>(|_: &Position| {
        true
    })
    .unwrap_or_default()
    .into_vec()
    .into_iter()
    .filter_map(|e| {
        let pos = component_of::<Position>(bot, e)?;
        let on_ground = component_of::<azalea::entity::Physics>(bot, e)?.on_ground();
        let mc_id = component_of::<MinecraftEntityId>(bot, e);
        let hp = component_of::<Health>(bot, e)
            .map(|h| h.0 as f64)
            .unwrap_or(20.0);
        let sneaking = component_of::<AbstractEntityShiftKeyDown>(bot, e)
            .map(|s| s.0)
            .unwrap_or(false);
        let using_item = component_of::<AbstractLivingUsingItem>(bot, e)
            .map(|u| u.0)
            .unwrap_or(false);
        let name = component_of::<GameProfileComponent>(bot, e)
            .map(|p| p.name.clone())
            .unwrap_or_default();
        if hp <= 0.0 || !can_be_fought(game_mode_of(bot, e)) {
            return None;
        }
        let relation = state.trk.lock().unwrap().relation(&name);
        Some(PlayerSnapshot {
            pos: azalea::Vec3::from(&pos),
            vel: azalea::Vec3::ZERO, // filled in below
            on_ground,
            hp,
            sneaking,
            using_item,
            gliding: component_of::<FallFlying>(bot, e).is_some_and(|f| f.0),
            mc_id,
            relation,
        })
    })
    .collect()
}

/// A player's game mode from the tab list (`None` if it isn't listed).
fn game_mode_of(bot: &Client, e: Entity) -> Option<GameMode> {
    let uuid = component_of::<GameProfileComponent>(bot, e)?.uuid;
    bot.component::<TabList>().ok()?.get(&uuid).map(|p| p.gamemode)
}

/// Creative and spectator players can't be hurt and may fly. No policy trains
/// against that, so they are left out entirely; an unknown mode counts as normal.
fn can_be_fought(mode: Option<GameMode>) -> bool {
    !matches!(mode, Some(GameMode::Creative | GameMode::Spectator))
}

/// What to do with nobody to fight: stand still and look level. The policy always
/// had an enemy in training, so its own output is meaningless then.
fn idle_action(pitch: f64) -> Action {
    Action { pitch_delta: (-pitch).clamp(-0.1, 0.1), ..Action::default() }
}

/// A nearby player as read from live entity state (see [`nearest_players`]).
struct PlayerSnapshot {
    pos: azalea::Vec3,
    /// In the sim's convention, see [`sim_velocity_from_movement`].
    vel: azalea::Vec3,
    on_ground: bool,
    hp: f64,
    sneaking: bool,
    using_item: bool,
    gliding: bool,
    /// Network entity id, for looking this player's held item up in the
    /// tracker's equipment map.
    mc_id: Option<MinecraftEntityId>,
    relation: Relation,
}

/// Nearest in-flight arrows, nearest first, position + velocity rotated
/// into the bot's yaw frame - the same ordering `sim/src/observation.rs`
/// produces.
fn nearest_projectiles(
    bot: &Client,
    self_pos: azalea::Vec3,
    rot: &impl Fn(f64, f64) -> (f64, f64),
    max: usize,
) -> Vec<ProjectileObs> {
    let mut found: Vec<(Entity, f64)> = entities_with::<AbstractArrow>(bot)
        .map(|e| (e, 1.0))
        .chain(entities_with::<SplashPotion>(bot).map(|e| (e, 2.0)))
        .chain(entities_with::<EnderPearl>(bot).map(|e| (e, 3.0)))
        .chain(entities_with::<WindCharge>(bot).map(|e| (e, 4.0)))
        .collect();
    let pos_of = |e: Entity| component_of::<Position>(bot, e).map(|p| azalea::Vec3::from(&p));
    let distance = |e: Entity| pos_of(e).map_or(f64::MAX, |p| p.distance_squared_to(self_pos));
    found.sort_by(|a, b| distance(a.0).total_cmp(&distance(b.0)));
    let mut out: Vec<ProjectileObs> = found
        .into_iter()
        .filter_map(|(e, kind)| {
            let pos = pos_of(e)?;
            let vel = component_of::<azalea::entity::Physics>(bot, e)?.velocity;
            let (rx, rz) = rot(pos.x - self_pos.x, pos.z - self_pos.z);
            let (vrx, vrz) = rot(vel.x, vel.z);
            Some(ProjectileObs {
                present: true,
                rel_x: rx,
                rel_y: pos.y - self_pos.y,
                rel_z: rz,
                vel_x: vrx,
                vel_y: vel.y,
                vel_z: vrz,
                kind,
            })
        })
        .take(max)
        .collect();
    out.resize_with(max, ProjectileObs::default);
    out
}

fn nearest_crystals(
    bot: &Client,
    self_pos: azalea::Vec3,
    rot: &impl Fn(f64, f64) -> (f64, f64),
    max: usize,
) -> Vec<CrystalObs> {
    let mut out: Vec<CrystalObs> = entities_with::<EndCrystal>(bot)
        .take(max)
        .filter_map(|e| {
            let pos = azalea::Vec3::from(&component_of::<Position>(bot, e)?);
            let (rel_x, rel_z) = rot(pos.x - self_pos.x, pos.z - self_pos.z);
            Some(CrystalObs { present: true, rel_x, rel_y: pos.y - self_pos.y, rel_z })
        })
        .collect();
    out.resize_with(max, CrystalObs::default);
    out
}

/// Every loaded entity with the marker `M`, nearest first.
fn entities_with<M: bevy_ecs::component::Component>(bot: &Client) -> impl Iterator<Item = Entity> {
    bot.nearest_entity_ids_by::<&Position, With<M>>(|_: &Position| true)
        .unwrap_or_default()
        .into_vec()
        .into_iter()
}

/// Port of `sim/src/blocks.rs::column_view` against the client's loaded
/// world: a `size` x `size` yaw-rotated grid (`col` = the sim's +x, the player's left,
/// `row` = forward), one `[top_rel, water, lava, cobweb]` per column, in the
/// same row-major order the sim emits. `top_rel` is `(surface_y - pos.y)`
/// normalised by `terrain_max_amplitude`.
fn block_column_view(
    bot: &Client,
    pos: azalea::Vec3,
    yaw: f64,
    size: usize,
    max_amp: f64,
) -> Vec<BlockColumnObs> {
    if size == 0 {
        return Vec::new();
    }
    let Ok(world) = bot.world() else {
        return vec![BlockColumnObs::default(); size * size];
    };
    let world = world.read();
    let (sin_y, cos_y) = yaw.sin_cos();
    let half = (size / 2) as i32;
    let inv_amp = 1.0 / max_amp.max(1e-3);
    let feet_y = pos.y.floor() as i32;

    let mut out = Vec::with_capacity(size * size);
    for row in 0..size as i32 {
        for col in 0..size as i32 {
            let ox = (col - half) as f64;
            let oz = (row - half) as f64;
            // world offset = ox * right(yaw) + oz * forward(yaw),
            // right = (cos, sin), forward = (-sin, cos)  (sim convention).
            let wx = pos.x + ox * cos_y - oz * sin_y;
            let wz = pos.z + ox * sin_y + oz * cos_y;
            let (bx, bz) = (wx.floor() as i32, wz.floor() as i32);

            // Topmost solid block at/below head height, scanning a small
            // window (the sim's arenas are near-flat; a live server isn't,
            // so clamp the search rather than the whole column).
            let mut surface_y = feet_y - 8;
            for y in (feet_y - 8..=feet_y + 4).rev() {
                let bs = world
                    .get_block_state(BlockPos::new(bx, y, bz))
                    .unwrap_or(BlockState::AIR);
                if bs.is_collision_shape_full() {
                    surface_y = y + 1;
                    break;
                }
            }

            let mut water = 0.0;
            let mut lava = 0.0;
            let mut cobweb = 0.0;
            for y in feet_y - 1..=feet_y + 3 {
                let bp = BlockPos::new(bx, y, bz);
                match world.get_fluid_state(bp).map(|f| f.kind) {
                    Some(FluidKind::Water) => water = 1.0,
                    Some(FluidKind::Lava) => lava = 1.0,
                    _ => {}
                }
                if let Some(bs) = world.get_block_state(bp) {
                    if is_cobweb(bs) {
                        cobweb = 1.0;
                    }
                }
            }

            let top_rel = ((surface_y as f64 - pos.y) * inv_amp).clamp(-3.0, 3.0);
            let top = world.get_block_state(BlockPos::new(bx, surface_y - 1, bz)).unwrap_or(BlockState::AIR);
            let obsidian = if top.to_trait().id() == "obsidian" { 1.0 } else { 0.0 };
            let anchor = anchor_charge(top).map_or(0.0, |charge| (charge + 1) as f64 / 5.0);
            out.push(BlockColumnObs { top_rel, water, lava, cobweb, obsidian, anchor });
        }
    }
    out
}

/// The charge (0 to 4) of a respawn anchor.
fn anchor_charge(bs: BlockState) -> Option<u32> {
    let block = bs.to_trait();
    if block.id() != "respawn_anchor" {
        return None;
    }
    block.get_property("charges")?.parse().ok()
}

fn is_cobweb(bs: BlockState) -> bool {
    bs.to_trait().id() == "cobweb"
}

/// `AZALEA_TRACE=1`: log one line per tick with the position, velocity and
/// the exact inputs sent, so the timestamp of a GrimAC flag (server log) can be
/// matched to what the bot was doing. Off by default (a line per tick).
fn trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AZALEA_TRACE").is_ok_and(|v| v != "0" && !v.is_empty()))
}

fn trace_tick(bot: &Client, tick: u64, safe: &SafeAction) {
    let (Some(pos), Some(phys)) = (
        own_component::<Position>(bot),
        own_component::<azalea::entity::Physics>(bot),
    ) else {
        return;
    };
    let using = own_component::<AbstractLivingUsingItem>(bot).map(|u| u.0).unwrap_or(false);
    info!(
        target: "azalea_trace",
        "t={tick} pos=({:.3},{:.3},{:.3}) vel=({:.4},{:.4},{:.4}) ground={} walk={:?} sprint={:?} jump={} sneak={} use={} srv_using={using} attack={} yaw={:.2} pitch={:.2}",
        pos.x, pos.y, pos.z, phys.velocity.x, phys.velocity.y, phys.velocity.z, phys.on_ground(),
        safe.walk, safe.sprint, safe.jump, safe.sneak, safe.use_item, safe.attack.is_some(),
        safe.yaw_deg, safe.pitch_deg,
    );
}

/// Right-click. As in vanilla, the off-hand gets its turn when the item in the main
/// hand does nothing: a potion there is thrown with the sword in hand.
fn use_item(bot: &Client) {
    let (.., held) = read_inventory(bot);
    let off_hand = !Item::from_id(held).has_use() && read_worn(bot).offhand.has_use();
    let hand = if off_hand { InteractionHand::OffHand } else { InteractionHand::MainHand };
    bot.ecs.write().write_message(StartUseItemEvent { entity: bot.entity, hand, force_block: None });
}

/// Execute a fully-sanitized [`SafeAction`] through Azalea's client API.
/// Every decision (look integration, sprint legality, which entity to hit,
/// attack/use mutual exclusion) was already made in `guard::Guard::sanitize`
/// - this function only performs, it decides nothing.
fn apply_action(bot: &Client, state: &State, safe: &SafeAction, tick: u64) {
    // Sprinting is a distinct client state from just moving forward: the
    // server only grants the sprint-knockback bonus / cancels crits when
    // the client is actually flagged sprinting, and `bot.walk` clears that
    // flag - so call exactly one of the two.
    match safe.sprint {
        Some(sprint_dir) => bot.sprint(sprint_dir),
        None => bot.walk(safe.walk),
    }

    bot.set_direction(safe.yaw_deg, safe.pitch_deg);
    apply_held_slot(bot, state, safe.held_slot, tick);
    bot.set_crouching(safe.sneak);

    if safe.release_use {
        bot.write_packet(ServerboundPlayerAction {
            action: PlayerAction::ReleaseUseItem,
            pos: BlockPos::new(0, 0, 0),
            direction: Direction::Down,
            seq: 0,
        });
    }

    if safe.jump {
        bot.jump();
    }

    if let Some(pos) = safe.mine {
        // `start_mining` is safe to call every tick with the same (or a new)
        // target - azalea checks internally and only sends abort+restart
        // packets when the target actually changed.
        bot.start_mining(pos);
        state.is_mining.store(true, Ordering::Relaxed);
    } else {
        // Only actually send the stop event on the falling edge: its handler
        // unconditionally unwraps the mine-target component, so firing it
        // while nothing is being mined would panic the ECS.
        if state.is_mining.swap(false, Ordering::Relaxed) {
            bot.ecs.write().write_message(StopMiningBlockEvent { entity: bot.entity });
        }
        if let Some(entity) = safe.attack {
            bot.attack(entity);
        } else if safe.use_item {
            // Raise the shield / draw the bow / eat / place / throw a
            // splash potion - azalea resolves what "use" means from the
            // held item and the block/entity under the crosshair.
            use_item(bot);
        }
    }
}

/// Nearest **enemy** players (scoreboard-team aware - see `mod tracker`),
/// nearest first, as raw entity ids for `bot.attack`. The legality guard
/// only ever swings at these, so the bot can't friendly-fire.
pub(crate) fn nearest_player_entities(bot: &Client, state: &State) -> Vec<Entity> {
    bot.nearest_entity_ids_by::<&Position, (With<PlayerMarker>, Without<LocalEntity>)>(|_: &Position| {
        true
    })
    .unwrap_or_default()
    .into_vec()
    .into_iter()
    .filter(|&e| {
        let name = component_of::<GameProfileComponent>(bot, e)
            .map(|p| p.name.clone())
            .unwrap_or_default();
        state.trk.lock().unwrap().relation(&name) == Relation::Enemy && can_be_fought(game_mode_of(bot, e))
    })
    .collect()
}

/// Minimum ticks between two inventory-screen hotkeys, so the policy can't
/// strobe the screen open and closed (an obvious anticheat flag). Selecting
/// a slot the item is *already* on is unlimited - it's just a number key.
const HOTKEY_MIN_GAP_TICKS: u64 = 10;

/// The last held-slot action swaps both hands (F), `kit.rs::SWAP_HANDS_ACTION`.
const SWAP_HANDS: usize = ITEMS.len();

/// Apply the policy's held-slot action, mirroring
/// `sim/src/kit.rs::HOTBAR_ACTION_DIM`: `0..HOTBAR_SLOTS` selects (presses)
/// that number key; `HOTBAR_SLOTS..` is a vanilla number-key hotkey for
/// `kit::Item` id `(a - HOTBAR_SLOTS)`.
///
/// The hotkey is resolved the least-invasive way possible: if the wanted
/// item is already sitting in some hotbar slot, just select that slot (no
/// container traffic at all). Only when it's buried in the main inventory
/// do we open the inventory screen, send the swap, and let the handle close
/// it - rate-limited by `HOTKEY_MIN_GAP_TICKS`. Any actual selected-slot
/// change starts the modern input-order swap lock-out via the tracker.
fn apply_held_slot(bot: &Client, state: &State, held_slot: i64, tick: u64) {
    let selected_now = bot
        .selected_hotbar_slot()
        .unwrap_or(0);

    let note_swap = |to: u8| {
        if to != selected_now {
            let ticks = state.consts.swap_lockout_ticks();
            state.trk.lock().unwrap().note_hotbar_swap(ticks);
        }
    };

    if (0..HOTBAR_SLOTS as i64).contains(&held_slot) {
        let want_slot = held_slot as u8;
        if want_slot != selected_now {
            bot.set_selected_hotbar_slot(want_slot);
            note_swap(want_slot);
        }
        return;
    }

    let item_id = (held_slot - HOTBAR_SLOTS as i64) as usize;
    if item_id == SWAP_HANDS {
        bot.write_packet(ServerboundPlayerAction {
            action: PlayerAction::SwapItemWithOffhand,
            pos: BlockPos::new(0, 0, 0),
            direction: Direction::Down,
            seq: 0,
        });
        state.trk.lock().unwrap().note_hotbar_swap(state.consts.swap_lockout_ticks());
        return;
    }
    let want = Item::from_id(item_id);
    if want == Item::Empty {
        return; // "empty hand" has no clean live equivalent - skip
    }

    // Potions don't stack: as in the sim, the next one comes out of the inventory
    // as long as there is one, and fills the selected slot.
    let stored = want.is_splash_potion()
        && bot
            .query_self::<&azalea::entity::inventory::Inventory, _>(|inv| stored_in_inventory(&inv.inventory_menu, want).is_some())
            .unwrap_or(false);

    // Already holdable with a plain number key?
    if stored {
        // Goes on to the swap below.
    } else if let Some(slot) = bot.query_self::<&azalea::entity::inventory::Inventory, _>(|inv| {
        let menu = &inv.inventory_menu;
        let hotbar = menu.hotbar_slots_range();
        (0..HOTBAR_SLOTS).find(|&i| {
            menu.slot(*hotbar.start() + i)
                .and_then(|s| s.as_present())
                .map(|d| Item::from_stack(d.kind, d))
                == Some(want)
        })
    }).ok().flatten() {
        let slot = slot as u8;
        if slot != selected_now {
            bot.set_selected_hotbar_slot(slot);
            note_swap(slot);
        }
        return;
    }

    // Buried in the main inventory: open the screen, swap, close.
    let last = state.last_hotkey_tick.load(Ordering::Relaxed);
    if tick.saturating_sub(last) < HOTKEY_MIN_GAP_TICKS {
        return;
    }
    let source_slot = bot.query_self::<&azalea::entity::inventory::Inventory, _>(|inv| {
        let menu = &inv.inventory_menu;
        let selected_menu_slot = *menu.hotbar_slots_range().start() + selected_now as usize;
        stored_in_inventory(menu, want).or_else(|| {
            menu.slots()
                .iter()
                .position(|s| s.as_present().map(|d| Item::from_stack(d.kind, d)) == Some(want))
                .filter(|&s| s != selected_menu_slot)
        })
    });
    let Ok(Some(source_slot)) = source_slot else { return };

    if let Ok(handle) = bot.open_inventory() {
        handle.click(SwapClick {
            source_slot: source_slot as u16,
            target_slot: selected_now,
        });
        // `handle` drops here, sending the close-container packet.
    }
    state.last_hotkey_tick.store(tick, Ordering::Relaxed);
    // The selected slot *index* is unchanged, but its contents just did -
    // that still costs the modern input-order lock-out.
    let ticks = state.consts.swap_lockout_ticks();
    state.trk.lock().unwrap().note_hotbar_swap(ticks);
}

/// The first slot of the inventory, without hotbar, armour and off-hand, that holds `want`.
fn stored_in_inventory(menu: &azalea::inventory::Menu, want: Item) -> Option<usize> {
    let hotbar = *menu.hotbar_slots_range().start();
    (hotbar - 27..hotbar).find(|&i| {
        menu.slot(i).and_then(|s| s.as_present()).map(|d| Item::from_stack(d.kind, d)) == Some(want)
    })
}

/// Azalea's movement API is 8-directional (+ none), not a continuous
/// vector, so we discretize the policy's continuous move_x/move_z output
/// into the nearest of those 9 states.
///
/// The sim's `+x` is `(cos yaw, sin yaw)`, which is the player's *left* (at yaw
/// 0 you look along +z with +x on your left), so a positive `move_x` is the A key.
/// azalea before 0.17 walked the wrong way for `Left` / `Right`, so there it had to be
/// the other way round.
pub(crate) fn discretize_walk_direction(move_x: f64, move_z: f64) -> WalkDirection {
    const DEAD_ZONE: f64 = 0.25;
    let forward = move_z > DEAD_ZONE;
    let backward = move_z < -DEAD_ZONE;
    let left = move_x > DEAD_ZONE;
    let right = move_x < -DEAD_ZONE;

    match (forward, backward, left, right) {
        (true, _, true, _) => WalkDirection::ForwardLeft,
        (true, _, _, true) => WalkDirection::ForwardRight,
        (true, _, _, _) => WalkDirection::Forward,
        (_, true, true, _) => WalkDirection::BackwardLeft,
        (_, true, _, true) => WalkDirection::BackwardRight,
        (_, true, _, _) => WalkDirection::Backward,
        (_, _, true, _) => WalkDirection::Left,
        (_, _, _, true) => WalkDirection::Right,
        _ => WalkDirection::None,
    }
}

/// Sprinting (like vanilla) only works while moving forward - there's no
/// such thing as sprinting backward or purely sideways.
pub(crate) fn sprint_direction_for(walk_dir: WalkDirection) -> Option<SprintDirection> {
    match walk_dir {
        WalkDirection::Forward => Some(SprintDirection::Forward),
        WalkDirection::ForwardLeft => Some(SprintDirection::ForwardLeft),
        WalkDirection::ForwardRight => Some(SprintDirection::ForwardRight),
        _ => None,
    }
}

/// Rotates a world-space horizontal vector into the yaw frame the policy sees:
/// `(along right, along forward)`, with right = (cos, sin) and forward =
/// (-sin, cos). Mirrors `rot` in the sim's `observation.rs`.
fn world_to_yaw_frame(dx: f64, dz: f64, sin_y: f64, cos_y: f64) -> (f64, f64) {
    (dx * cos_y + dz * sin_y, dz * cos_y - dx * sin_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creative_and_spectator_players_are_not_fought() {
        assert!(!can_be_fought(Some(GameMode::Creative)) && !can_be_fought(Some(GameMode::Spectator)));
        assert!(can_be_fought(Some(GameMode::Survival)) && can_be_fought(Some(GameMode::Adventure)));
        assert!(can_be_fought(None));
    }

    /// The patch in `vendor/azalea-client`: the server starts the charge again on a swap.
    #[test]
    fn taking_another_item_starts_the_attack_charge_again() {
        use azalea::attack::{increment_ticks_since_last_attack, LastMainHand, TicksSinceLastAttack};
        use azalea::ecs::{system::RunSystemOnce, world::World};
        use azalea::entity::inventory::Inventory;

        let mut inventory = Inventory::default();
        let first = *inventory.inventory_menu.hotbar_slots_range().start();
        *inventory.inventory_menu.slot_mut(first).unwrap() = ItemKind::DiamondSword.into();
        *inventory.inventory_menu.slot_mut(first + 1).unwrap() = ItemKind::SplashPotion.into();
        let mut world = World::new();
        let bot = world.spawn((TicksSinceLastAttack(20), LastMainHand::default(), inventory)).id();
        let mut ticks_with = |slot: u8| {
            world.get_mut::<Inventory>(bot).unwrap().selected_hotbar_slot = slot;
            world.run_system_once(increment_ticks_since_last_attack).unwrap();
            world.get::<TicksSinceLastAttack>(bot).unwrap().0
        };
        assert_eq!([ticks_with(0), ticks_with(0)], [21, 22]);
        assert_eq!([ticks_with(1), ticks_with(1)], [0, 1]);
        assert_eq!([ticks_with(0), ticks_with(0)], [0, 1]);
    }

    #[test]
    fn idling_levels_the_view_and_presses_nothing() {
        let a = idle_action(-1.2);
        assert_eq!((a.pitch_delta, a.yaw_delta, a.move_x, a.move_z), (0.1, 0.0, 0.0, 0.0));
        assert!(!a.jump && !a.attack && !a.sprint && !a.use_item && !a.sneak);
        assert_eq!(idle_action(0.05).pitch_delta, -0.05);
    }

    #[test]
    fn dead_ahead_is_plus_z_in_the_yaw_frame_at_every_yaw() {
        for i in 0..16 {
            let (sin_y, cos_y) = (i as f64 * std::f64::consts::PI / 8.0).sin_cos();
            let (x, z) = world_to_yaw_frame(-sin_y * 3.0, cos_y * 3.0, sin_y, cos_y);
            assert!(x.abs() < 1e-9 && (z - 3.0).abs() < 1e-9, "ahead -> ({x}, {z})");
            let (x, z) = world_to_yaw_frame(cos_y * 3.0, sin_y * 3.0, sin_y, cos_y);
            assert!((x - 3.0).abs() < 1e-9 && z.abs() < 1e-9, "left -> ({x}, {z})");
        }
    }

    #[test]
    fn a_positive_move_x_is_the_players_left() {
        assert_eq!(discretize_walk_direction(1.0, 0.0), WalkDirection::Left);
        assert_eq!(discretize_walk_direction(-1.0, 1.0), WalkDirection::ForwardRight);
        assert_eq!(discretize_walk_direction(0.2, -1.0), WalkDirection::Backward);
    }

    #[test]
    fn velocities_match_the_sims_convention() {
        let moved = azalea::Vec3::new(0.28, 0.1, 0.0);
        let ground = sim_velocity_from_movement(moved, true);
        assert!((ground.x - 0.28 * 0.546).abs() < 1e-9 && ground.y == 0.0);
        let air = sim_velocity_from_movement(moved, false);
        assert!((air.x - 0.28 * 0.91).abs() < 1e-9 && air.y == 0.1);
        // Standing still, and the tick after a 0.42 jump: vanilla stores
        // (0.42 - 0.08) * 0.98, the sim the 0.42 it moved.
        assert_eq!(sim_vertical_velocity(-0.0784, true), 0.0);
        assert!((sim_vertical_velocity((0.42 - 0.08) * 0.98, false) - 0.42).abs() < 1e-9);
    }

    #[test]
    fn only_what_does_something_is_used_before_the_off_hand() {
        assert!(!Item::Sword.has_use() && !Item::Empty.has_use());
        assert!(Item::SplashHealing.has_use() && Item::Shield.has_use() && Item::GoldenApple.has_use());
        assert!(Item::SplashHealing.is_splash_potion() && Item::SplashRegeneration.is_splash_potion());
        assert!(!Item::GoldenHead.is_splash_potion() && !Item::Mace.is_splash_potion());
    }

    #[test]
    fn splash_potion_contents_map_to_the_kit_ids() {
        assert_eq!(Item::from_potion(Potion::Healing), Item::SplashHealing);
        assert_eq!(Item::from_potion(Potion::StrongHealing), Item::SplashHealing);
        assert_eq!(Item::from_potion(Potion::Harming), Item::SplashHarming);
        assert_eq!(Item::from_potion(Potion::Poison), Item::SplashPoison);
        assert_eq!(Item::from_potion(Potion::LongPoison), Item::SplashPoison);
        assert_eq!(Item::from_potion(Potion::StrongPoison), Item::SplashPoison);
        assert_eq!(Item::from_potion(Potion::Swiftness), Item::SplashSpeed);
        assert_eq!(Item::from_potion(Potion::Strength), Item::SplashStrength);
        assert_eq!(Item::from_potion(Potion::LongRegeneration), Item::SplashRegeneration);
        assert_eq!(Item::from_potion(Potion::LongFireResistance), Item::SplashFireResistance);
    }

    #[test]
    fn a_potion_the_kit_does_not_model_is_empty() {
        assert_eq!(Item::from_potion(Potion::Water), Item::Empty);
        assert_eq!(Item::from_potion(Potion::NightVision), Item::Empty);
        assert_eq!(Item::from_potion(Potion::WaterBreathing), Item::Empty);
    }

    #[test]
    fn item_ids_round_trip_through_from_id() {
        for (id, item) in ITEMS.into_iter().enumerate() {
            assert_eq!((item.id(), Item::from_id(id)), (id, item));
        }
        assert_eq!(Item::from_id(0), Item::Empty);
        assert_eq!(Item::from_id(999), Item::Empty); // out of range -> Empty, not a panic
    }

    #[test]
    fn only_a_respawn_anchor_has_a_charge() {
        let empty = BlockState::from(azalea::registry::builtin::BlockKind::RespawnAnchor);
        assert_eq!(anchor_charge(empty), Some(0));
        assert_eq!(anchor_charge(BlockState::AIR), None);
    }

    #[test]
    fn only_pickaxe_and_axe_are_mining_tools() {
        assert!(Item::Pickaxe.is_mining_tool());
        assert!(Item::Axe.is_mining_tool());
        assert!(!Item::Sword.is_mining_tool());
        assert!(!Item::Empty.is_mining_tool());
    }
}
