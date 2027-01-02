//! One self-contained match: two teams of `team_size` players, the live
//! projectile list and the block grid. `step` runs the whole tick - per
//! player input + physics (`player`), wall / player collisions, melee
//! (`combat`), projectiles (`projectile`), the block grid, match-end - then
//! builds each slot's observation (`observation`) and re-randomizes the
//! spawns in place for the next match.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::blocks::{Block, BlockWorld, Cell, FluidKind, MAX_ANCHOR_CHARGE};
use crate::combat::{self, Swing, Target};
use crate::config::cfg;
use crate::crystal::{self, Crystal};
use crate::explosion::{self, Blast, ANCHOR_RADIUS, CRYSTAL_RADIUS};
use crate::kit::{loadout, Item};
use crate::observation;
use crate::physics::{aabb_overlap, look_direction, pair_mut, Aabb, Vec3, DT, EYE_HEIGHT, PLAYER_HEIGHT};
use crate::player::{self, half_trip_ticks, Player};
use crate::projectile::{self, Projectile};
use crate::protocol::{Action, Observation};
use crate::spear;
use crate::terrain::Terrain;

pub struct Arena {
    pub players: Vec<Player>,
    pub projectiles: Vec<Projectile>,
    /// Melee attacks on their way to the server.
    swings: Vec<Swing>,
    pub(crate) crystals: Vec<Crystal>,
    next_crystal_id: u32,
    /// Uses of crystals and anchors on their way to the server: ticks left, player, what.
    late_uses: Vec<(u32, usize, LateUse)>,
    pub world: BlockWorld,
    pub time_left: f32,
    pub terrain: Terrain,
    team_size: usize,
    rng: StdRng,
    /// Reused collision-candidate buffer for `player::integrate` - cleared
    /// and refilled each call, never reallocated after warm-up.
    collision_scratch: Vec<Aabb>,
    /// Each slot's (yaw, pitch) turn last tick, for `turn_jerk_penalty`.
    prev_turn: Vec<(f32, f32)>,
    /// Each slot's [`buttons`] last tick, for `fidget_penalty`.
    prev_buttons: Vec<[i8; 5]>,
    /// Each slot's running average strafe key (-1 left .. 1 right), for
    /// `strafe_bias_penalty`.
    strafe_avg: Vec<f32>,
    /// Melee hits each slot has landed in a row without being hit back.
    combo: Vec<u32>,
    /// Each slot's hit that may still turn out free, for `free_hit_bonus`: whom it
    /// hit, and for how many more ticks an answer spoils it.
    unanswered: Vec<Option<(usize, u32)>>,
    /// Each slot's deflection in progress, for `deflect_bonus`.
    deflection: Vec<Deflection>,
}

/// A use whose result only the server decides.
#[derive(Clone, Copy)]
enum LateUse {
    /// Put an end crystal on this block.
    PlaceCrystal(Cell),
    /// Set off the respawn anchor there.
    Detonate(Cell),
}

/// The combo bonus stops growing after this many hits in a row.
pub(crate) const MAX_COMBO_STEPS: u32 = 3;

/// A hit is free if the attacker takes none within this many ticks before or after it.
pub(crate) const FREE_HIT_TICKS: u32 = 8;

/// A sprint hit counts as a deflection up to this many ticks after being hit.
pub(crate) const DEFLECT_TICKS: u32 = 12;
/// Share of `deflect_bonus` paid for the deflection itself; the hit that follows pays the rest.
const DEFLECT_FIRST_SHARE: f32 = 0.3;
/// The hit that follows a deflection must land within this many ticks of being hit.
const DEFLECT_FOLLOW_TICKS: u32 = 40;

#[derive(Clone, Copy, Debug)]
struct Deflection {
    /// Ticks since the last full melee hit taken.
    since_hit: u32,
    /// Answered it with a sprint hit, and wasn't hit since.
    landed: bool,
}

impl Deflection {
    const NONE: Self = Self { since_hit: u32::MAX, landed: false };
}

/// How fast the average strafe key follows the current one, per tick (~2 s).
const STRAFE_AVG_RATE: f32 = 1.0 / 40.0;

/// Share of a press's `fidget` cost charged for each tick a button stays down.
const HELD_BUTTON_COST: f32 = 0.25;
/// Jump, sneak, use, the strafe key (-1 left, 0 none, 1 right) and hotbar key.
fn buttons(a: &Action) -> [i8; 5] {
    [a.jump as i8, a.sneak as i8, a.use_item as i8, player::key(a.move_x) as i8, a.slot as i8]
}

/// How fidgety this tick's buttons are: 1 per press, release, strafe or slot change,
/// plus [`HELD_BUTTON_COST`] for each of jump, sneak and use that is down.
fn fidget(prev: [i8; 5], now: [i8; 5]) -> f32 {
    let changes = prev.iter().zip(&now).filter(|(a, b)| a != b).count();
    let held: i8 = now[..3].iter().sum();
    changes as f32 + HELD_BUTTON_COST * held as f32
}

/// Per-agent-slot outcome of one `step`: the raw damage / event flags that
/// feed both the scalar `reward` and the tail of the `Observation`.
#[derive(Default, Clone, Copy)]
pub(crate) struct StepEvents {
    pub damage_dealt: f32,
    pub damage_taken: f32,
    pub friendly_damage: f32,
    pub swept: bool,
    /// `swept`, because the weapon hadn't recharged.
    pub weak: bool,
    /// `swept` with W still held after a sprint hit.
    pub sprint_sweep: bool,
    /// A `sprint_sweep` on somebody who is moving away.
    pub chase_sweep: bool,
    pub won: bool,
    pub lost: bool,
    pub done: bool,
    /// Change in the approach / aim shaping potential over this tick
    /// (already weighted by the reward config; 0 with shaping off).
    pub shaping: f32,
    /// Radians the crosshair moved this tick (|yaw| + |pitch|).
    pub turn: f32,
    /// Radians the turn rate changed since last tick (|yaw| + |pitch|).
    pub turn_jerk: f32,
    /// Angle to the nearest living enemy / pi (0 = dead on, 1 = behind).
    /// Only computed while `aim_error_penalty` is on.
    pub aim_error: f32,
    /// 1 for holding attack with nobody under the crosshair (or a hit the server refused), `1 - charge` for one that connected.
    pub swing_waste: f32,
    /// Button churn this tick, see [`fidget`].
    pub fidget: f32,
    /// How one-sided recent strafing was, 0..1.
    pub strafe_bias: f32,
    /// Jumped off the ground this tick.
    pub jumped: bool,
    /// Slot this player's melee swing hit for full damage (a new hurt window).
    pub full_hit_on: Option<usize>,
    /// That hit was made with a recharged weapon.
    pub charged_hit: bool,
    /// Landed a critical hit that opened a new hurt window.
    pub crit: bool,
    /// Landed a sprint hit that opened a new hurt window.
    pub sprint_hit: bool,
    /// Combo steps scored (positive) or suffered (negative) this tick.
    pub combo: f32,
    /// A free hit confirmed (1) or suffered (-1) this tick, see [`FREE_HIT_TICKS`].
    pub free_hit: f32,
    /// Share of a deflection scored (positive) or suffered (negative) this tick.
    pub deflected: f32,
}

impl StepEvents {
    pub(crate) fn reward(&self) -> f32 {
        self.reward_with(&cfg().reward)
    }

    /// `reward` under an explicit config (the global one is install-once, so
    /// unit tests exercise the terms through this).
    fn reward_with(&self, r: &crate::config::RewardConfig) -> f32 {
        let mut reward = self.damage_dealt * r.per_hp_dealt - self.damage_taken * r.per_hp_taken;
        reward -= self.friendly_damage * r.friendly_fire_penalty;
        reward += self.shaping;
        reward += self.combo * r.combo_bonus + self.deflected * r.deflect_bonus + self.free_hit * r.free_hit_bonus;
        reward += self.crit as u8 as f32 * r.crit_bonus + self.chase_sweep as u8 as f32 * r.chase_sweep_bonus;
        reward -= self.turn * r.turn_penalty
            + self.turn_jerk * r.turn_jerk_penalty
            + self.aim_error * r.aim_error_penalty
            + self.swing_waste * r.swing_waste_penalty
            + self.fidget * r.fidget_penalty
            + self.strafe_bias * r.strafe_bias_penalty
            + self.jumped as u8 as f32 * r.jump_penalty;
        if self.swept {
            reward -= match (self.weak, self.sprint_sweep) {
                (true, _) => r.weak_hit_penalty,
                (_, true) => r.sprint_sweep_penalty,
                _ => None,
            }
            .unwrap_or(r.sweep_penalty);
        }
        if self.won {
            reward += r.win;
        }
        if self.lost {
            reward -= r.loss;
        }
        if self.done && !self.won && !self.lost {
            reward -= r.draw_penalty;
        }
        reward
    }
}

/// How common each range of pings (ms) is: `(share, from, to)`.
const PING_BANDS: [(f32, f32, f32); 3] = [(0.55, 20.0, 50.0), (0.25, 50.0, 90.0), (0.20, 5.0, 20.0)];

/// A player's ping for one match, within the configured limits.
fn roll_ping(rng: &mut StdRng) -> f32 {
    let mut roll = rng.gen::<f32>();
    let mut band = PING_BANDS[0];
    for b in PING_BANDS {
        band = b;
        if roll < b.0 {
            break;
        }
        roll -= b.0;
    }
    rng.gen_range(band.1..band.2).clamp(cfg().min_ping_ms, cfg().max_ping_ms)
}

fn random_view(p: &mut Player, rng: &mut StdRng) {
    p.yaw = rng.gen_range(-std::f32::consts::PI..std::f32::consts::PI);
    p.pitch = rng.gen_range(-1.4..1.4);
}

/// Put a player who faces the enemy into some moment of a fight: running in, flying
/// back from a hit, falling from a jump, or standing.
fn put_mid_fight(p: &mut Player, rng: &mut StdRng) {
    let (sin, cos) = p.yaw.sin_cos();
    let moment = rng.gen_range(0..4);
    // Blocks per tick toward the enemy and up, and blocks above the ground.
    let (toward, up, height) = match moment {
        0 => (rng.gen_range(0.1..0.28), 0.0, 0.0),
        1 => (rng.gen_range(-0.45..-0.2), rng.gen_range(-0.3..0.36), rng.gen_range(0.1..0.8)),
        2 => (rng.gen_range(0.15..0.33), rng.gen_range(-0.35..0.0), rng.gen_range(0.2..1.2)),
        _ => (0.0, 0.0, 0.0),
    };
    p.vel = Vec3::new(-sin * toward, up, cos * toward);
    p.pos.y += height;
    p.on_ground = height == 0.0;
    p.fall_distance = if up < 0.0 { 0.1 } else { 0.0 };
    p.sprinting = toward > 0.0;
    p.time_since_last_attack = rng.gen_range(0.0..1.0);
    p.hp = rng.gen_range(0.4..=1.0) * combat::MAX_HP;
}

/// Share of the players with used-up effect potions (`random_start_spent`) that have none left at all.
const ALL_SPENT_SHARE: f32 = 0.5;

/// Share of the mid-fight starts that are a chase, see [`put_in_chase`].
const CHASE_START_SHARE: f32 = 0.35;

/// Put a player who faces the enemy a moment after a sprint hit: the one who landed it
/// (`chaser`) still runs with W held, the other one backs off. A policy that always lets
/// go of W after a hit never gets here by itself, so it can't learn a sprint sweep.
fn put_in_chase(p: &mut Player, chaser: bool, rng: &mut StdRng) {
    let (sin, cos) = p.yaw.sin_cos();
    let toward = if chaser { rng.gen_range(0.12..0.22) } else { rng.gen_range(-0.25..-0.1) };
    p.vel = Vec3::new(-sin * toward, 0.0, cos * toward);
    p.sprinting = chaser;
    p.sprint_spent = chaser;
    // Seconds since the last swing; a sword needs 0.625.
    p.time_since_last_attack = rng.gen_range(0.3..0.6);
    p.hp = rng.gen_range(0.4..=1.0) * combat::MAX_HP;
}

/// A spot right below a block step on the way to `target`, where walking straight on
/// gets stuck: walks there from random places within `max_r` of the centre until one
/// is in the way. `None` if there is none (flat terrain).
fn spot_below_step(terrain: &Terrain, target: Vec3, max_r: f32, rng: &mut StdRng) -> Option<Vec3> {
    // Far enough away that the way there matters, not just the fight.
    const MIN_DIST: f32 = 4.0;
    const STRIDE: f32 = 0.1;
    const AHEAD: f32 = 0.6;
    // Highest ground under a player's hitbox.
    let ground = |x: f32, z: f32| {
        [(-0.3, -0.3), (-0.3, 0.3), (0.3, -0.3), (0.3, 0.3)]
            .iter()
            .map(|(ox, oz)| terrain.surface_y(x + ox, z + oz))
            .fold(f32::MIN, f32::max)
    };
    (0..20).find_map(|_| {
        let (r, a) = (rng.gen_range(0.0..max_r), rng.gen_range(0.0..std::f32::consts::TAU));
        let (x, z) = (r * a.cos(), r * a.sin());
        let (dx, dz) = (target.x - x, target.z - z);
        let dist = dx.hypot(dz);
        let strides = ((dist - MIN_DIST) / STRIDE).max(0.0) as usize;
        let at = |i: usize| (x + dx / dist * STRIDE * i as f32, z + dz / dist * STRIDE * i as f32);
        (0..strides).find_map(|i| {
            let ((x, z), (nx, nz)) = (at(i), at(i + 1));
            let y = ground(x, z);
            // Dead ahead too: a player slides past a step that only clips its side.
            let ahead = terrain.surface_y(x + dx / dist * AHEAD, z + dz / dist * AHEAD);
            (ground(nx, nz) == y + 1.0 && ahead == y + 1.0).then_some(Vec3::new(x, y, z))
        })
    })
}

/// How far ahead of a player's middle a step makes a jump a climb: 0.4 blocks in
/// front of their hitbox.
const STEP_LOOK_AHEAD: f32 = 0.7;

fn horizontal_dist(a: &Player, b: &Player) -> f32 {
    ((a.pos.x - b.pos.x).powi(2) + (a.pos.z - b.pos.z).powi(2)).sqrt()
}

/// `-approach_per_block * dist + aim_bonus * cos(aim error)` of `me` against
/// `enemy`, with the error from [`aim_error`].
fn potential(r: &crate::config::RewardConfig, me: &Player, enemy: &Player) -> f32 {
    let mut phi = -r.approach_per_block * horizontal_dist(me, enemy);
    if r.aim_bonus != 0.0 {
        phi += r.aim_bonus * (std::f32::consts::PI * aim_error(me, enemy)).cos();
    }
    phi
}

/// How far `me` aims past `enemy`'s centre: sideways and up/down error together,
/// 0..1 (1 = half a turn). Not the angle between the two directions: with the enemy
/// behind, looking at the sky would halve that without turning at all. Sideways
/// counts less within a block, where it says little.
fn aim_error(me: &Player, enemy: &Player) -> f32 {
    use std::f32::consts::{PI, TAU};
    let (dx, dz) = (enemy.pos.x - me.pos.x, enemy.pos.z - me.pos.z);
    let dy = enemy.pos.y - me.pos.y + PLAYER_HEIGHT * 0.5 - EYE_HEIGHT;
    let dist = dx.hypot(dz);
    let yaw = ((-dx).atan2(dz) - me.yaw + PI).rem_euclid(TAU) - PI;
    let pitch = (-dy).atan2(dist) - me.pitch;
    (yaw * dist.min(1.0)).hypot(pitch).min(PI) / PI
}

impl Arena {
    pub fn new(seed: u64) -> Self {
        let team_size = cfg().team_size.max(1);
        let mut rng = StdRng::seed_from_u64(seed);
        let terrain = new_terrain(&mut rng);
        let players = (0..2 * team_size)
            .map(|i| Player::new(if i < team_size { 0 } else { 1 }))
            .collect();
        let mut arena = Arena {
            players,
            projectiles: Vec::new(),
            swings: Vec::new(),
            crystals: Vec::new(),
            next_crystal_id: 0,
            late_uses: Vec::new(),
            world: BlockWorld::default(),
            time_left: cfg().match_time_seconds,
            terrain,
            team_size,
            rng,
            collision_scratch: Vec::new(),
            prev_turn: vec![(0.0, 0.0); 2 * team_size],
            prev_buttons: vec![[0; 5]; 2 * team_size],
            strafe_avg: vec![0.0; 2 * team_size],
            combo: vec![0; 2 * team_size],
            unanswered: vec![None; 2 * team_size],
            deflection: vec![Deflection::NONE; 2 * team_size],
        };
        arena.randomize_spawns();
        arena
    }

    fn team_range(&self, team: u8) -> std::ops::Range<usize> {
        if team == 0 {
            0..self.team_size
        } else {
            self.team_size..2 * self.team_size
        }
    }

    /// Shaping potential of player `i`: `-approach_per_block * dist +
    /// aim_bonus * cos(aim error)` against the nearest living enemy, 0 when
    /// there is none (the terminal convention). Uses true (un-lagged)
    /// positions. Callers skip it entirely when both weights are 0.
    fn shaping_potential(&self, i: usize) -> f32 {
        self.nearest_enemy(i).map_or(0.0, |enemy| potential(&cfg().reward, &self.players[i], enemy))
    }

    fn nearest_enemy(&self, i: usize) -> Option<&Player> {
        let me = &self.players[i];
        self.players
            .iter()
            .filter(|p| p.team != me.team && p.alive())
            .min_by(|a, b| horizontal_dist(me, a).total_cmp(&horizontal_dist(me, b)))
    }

    fn team_alive(&self, team: u8) -> bool {
        self.team_range(team).any(|i| self.players[i].alive())
    }

    /// Points each living player in a random direction with probability `chance`
    /// (`random_turns_per_minute`).
    fn throw_views(&mut self, chance: f32) {
        if chance <= 0.0 {
            return;
        }
        for p in self.players.iter_mut().filter(|p| p.alive()) {
            if self.rng.gen::<f32>() < chance {
                random_view(p, &mut self.rng);
            }
        }
    }

    /// Fresh terrain, cleared blocks/projectiles, and every player dropped
    /// back on the platform in two facing lines with a full kit - the
    /// "instant reset" the training loop needs on match end.
    fn randomize_spawns(&mut self) {
        self.terrain = new_terrain(&mut self.rng);
        self.projectiles.clear();
        self.swings.clear();
        self.crystals.clear();
        self.late_uses.clear();
        self.world.clear();

        let angle: f32 = self.rng.gen_range(0.0..std::f32::consts::TAU);
        // Half the gap between the two lines: normally wide apart, sometimes close.
        let mut dist = cfg().arena_radius * 0.6;
        if self.rng.gen::<f32>() < cfg().random_start_view {
            dist = self.rng.gen_range(1.0..dist.max(1.1));
        }
        let u = Vec3::new(angle.cos(), 0.0, angle.sin());
        let tangent = Vec3::new(-angle.sin(), 0.0, angle.cos());
        let spacing = 1.5_f32;
        let k = self.team_size as f32;
        let max_r = cfg().arena_radius * 0.9;
        let l = loadout(cfg().kit);
        let chance = cfg().random_start_exchange;
        let mid_fight = chance > 0.0 && self.rng.gen::<f32>() < chance;
        if mid_fight {
            dist = self.rng.gen_range(0.6..2.5);
        }
        // The team that just landed a sprint hit and still holds W, if any.
        let chasing = (mid_fight && self.rng.gen::<f32>() < CHASE_START_SHARE).then(|| self.rng.gen_range(0u8..2));
        if chasing.is_some() {
            dist = self.rng.gen_range(1.2..1.7);
        }
        let blocked = (!mid_fight && self.rng.gen::<f32>() < cfg().random_start_blocked)
            .then(|| self.rng.gen_range(0..self.players.len()));

        for team in 0u8..2 {
            let sign = if team == 0 { 1.0 } else { -1.0 };
            let centroid = Vec3::new(sign * dist * u.x, 0.0, sign * dist * u.z);
            let enemy_centroid = Vec3::new(-centroid.x, 0.0, -centroid.z);
            for (m, idx) in self.team_range(team).enumerate() {
                let off = (m as f32 - (k - 1.0) / 2.0) * spacing;
                let mut x = centroid.x + tangent.x * off;
                let mut z = centroid.z + tangent.z * off;
                let r = (x * x + z * z).sqrt();
                if r > max_r {
                    x *= max_r / r;
                    z *= max_r / r;
                }
                let mut pos = Vec3::new(x, self.terrain.surface_y(x, z), z);
                if blocked == Some(idx) {
                    pos = spot_below_step(&self.terrain, enemy_centroid, max_r, &mut self.rng).unwrap_or(pos);
                }
                let yaw = yaw_towards(Vec3::new(pos.x, 0.0, pos.z), enemy_centroid);
                self.players[idx].respawn(pos, yaw, &l);
                // No draw when it is off, so that seeded runs stay the same.
                let chance = cfg().random_start_effects;
                if chance > 0.0 && self.rng.gen::<f32>() < chance {
                    let rng = &mut self.rng;
                    self.players[idx].effects.shorten(|| rng.gen());
                }
                let chance = cfg().random_start_spent;
                if chance > 0.0 && self.rng.gen::<f32>() < chance {
                    let all = self.rng.gen::<f32>() < ALL_SPENT_SHARE;
                    let rng = &mut self.rng;
                    let left = |have| if all { 0 } else { rng.gen_range(0..=have) };
                    self.players[idx].spend_potions(l.start_effects, left);
                }
                if mid_fight {
                    match chasing {
                        Some(chaser) => put_in_chase(&mut self.players[idx], chaser == team, &mut self.rng),
                        None => put_mid_fight(&mut self.players[idx], &mut self.rng),
                    }
                } else if self.rng.gen::<f32>() < cfg().random_start_view {
                    random_view(&mut self.players[idx], &mut self.rng);
                }
                // A real connection's latency is roughly stable over a match,
                // not white noise - roll the baseline once here.
                let ping = roll_ping(&mut self.rng);
                self.players[idx].base_ping_ms = ping;
                self.players[idx].ping_ms = ping;
                self.players[idx].delay_ms = ping;
            }
        }
        self.time_left = cfg().match_time_seconds;
        self.prev_turn.fill((0.0, 0.0));
        self.prev_buttons.fill([0; 5]);
        self.strafe_avg.fill(0.0);
        self.combo.fill(0);
        self.unanswered.fill(None);
        self.deflection.fill(Deflection::NONE);
    }

    #[allow(clippy::needless_range_loop)]
    pub fn step(&mut self, actions: &[Action]) -> Vec<Observation> {
        let n = self.players.len();
        assert_eq!(actions.len(), n, "expected {n} actions, got {}", actions.len());
        let cfg_ = cfg();

        // Vanilla netcode is client-authoritative for your own movement: your
        // input has zero delay. What lags is your view of others and of your own
        // health (`observation::build`), your attacks on their way to the server
        // (`Swing`) and the knockback you take (`receive_knockback`).
        for i in 0..n {
            let jitter = self.rng.gen_range(-cfg_.ping_jitter_ms..=cfg_.ping_jitter_ms);
            let chance = cfg_.lag_spikes_per_minute / 60.0 * DT;
            let spike = (chance > 0.0 && self.rng.gen::<f32>() < chance)
                .then(|| (self.rng.gen::<f32>() * cfg_.lag_spike_max_ms, self.rng.gen_range(5..=20)));
            self.players[i].roll_latency(jitter, spike);
        }
        let eff = actions;

        let mut ev = vec![StepEvents::default(); n];

        let shaped = cfg_.reward.approach_per_block != 0.0 || cfg_.reward.aim_bonus != 0.0;
        let phi_before: Vec<f32> = if shaped { (0..n).map(|i| self.shaping_potential(i)).collect() } else { Vec::new() };

        // Tick down hurt-invulnerability.
        for p in &mut self.players {
            if p.hurt_time_left > 0.0 {
                p.hurt_time_left = (p.hurt_time_left - DT).max(0.0);
                if p.hurt_time_left == 0.0 {
                    p.last_damage = 0.0;
                }
            }
        }

        // A client turns and clicks before it moves (`Minecraft.tick`), so an attack
        // starts from where the player was, with last tick's sprint and fall.
        for i in 0..n {
            if !self.players[i].alive() {
                continue;
            }
            let (yaw, pitch) = (self.players[i].yaw, self.players[i].pitch);
            player::apply_look_and_hotbar(&mut self.players[i], &eff[i]);
            let turn = (self.players[i].yaw - yaw, self.players[i].pitch - pitch);
            let prev = std::mem::replace(&mut self.prev_turn[i], turn);
            ev[i].turn = if self.flying_out(i) { 0.0 } else { turn.0.abs() + turn.1.abs() };
            let now = buttons(&actions[i]);
            ev[i].fidget = fidget(std::mem::replace(&mut self.prev_buttons[i], now), now);
            self.strafe_avg[i] += (now[3] as f32 - self.strafe_avg[i]) * STRAFE_AVG_RATE;
            ev[i].strafe_bias = self.strafe_avg[i].abs();
            ev[i].turn_jerk = (turn.0 - prev.0).abs() + (turn.1 - prev.1).abs();
            self.click(i, &eff[i], &mut ev);
        }

        // Item use + physics + environmental effects.
        for i in 0..n {
            if !self.players[i].alive() {
                continue;
            }
            let grounded = self.players[i].on_ground;
            let climbing = grounded && self.step_ahead(i, &eff[i]);
            let mut action = eff[i];
            if self.players[i].clicks_use(action.use_item) && !action.sneak && self.use_anchor(i) {
                action.use_item = false;
            }
            player::apply_use_and_movement(&mut self.players[i], &action);
            ev[i].jumped = grounded && !climbing && !self.players[i].knocked && !self.players[i].on_ground;

            if let Some(shot) = self.players[i].pending_shot.take() {
                projectile::spawn(&mut self.projectiles, &mut self.players[i], i, shot, &mut self.rng);
            }
            if let Some(item) = self.players[i].pending_place.take() {
                self.place_from_item(i, item);
            }
            if let Some(item) = self.players[i].pending_throw.take() {
                projectile::throw_item(&mut self.projectiles, &mut self.players[i], i, item);
            }

            let pre_contact = self.world.player_contact(self.players[i].pos);
            let wall_damage = player::integrate(
                &mut self.players[i],
                &self.terrain,
                &self.world,
                pre_contact,
                &mut self.collision_scratch,
            );
            ev[i].damage_taken += wall_damage;

            let block_dmg =
                player::apply_block_effects(&mut self.players[i], &self.world, &self.terrain);
            if block_dmg > 0.0 {
                ev[i].damage_taken += block_dmg;
            }
        }

        // Overlapping players push each other, which the next move applies.
        for i in 0..n {
            for j in (i + 1)..n {
                if self.players[i].alive() && self.players[j].alive() {
                    let (a, b) = pair_mut(&mut self.players, i, j);
                    player::push_apart(a, b);
                }
            }
        }
        self.land_swings(&mut ev);
        spear::charge_all(&mut self.players, &self.world, &self.terrain, &mut ev);
        for (p, e) in self.players.iter_mut().zip(&mut ev) {
            e.damage_taken += p.land_falls();
        }
        self.land_uses(&mut ev);

        self.score_free_hits(&mut ev);
        self.score_combos(&mut ev);

        let blasts = projectile::step_all(
            &mut self.projectiles,
            &mut self.players,
            &mut self.crystals,
            &self.world,
            &self.terrain,
            &mut ev,
        );
        for blast in blasts {
            self.explode(&blast, &mut ev);
        }

        for p in &mut self.players {
            p.receive_knockback();
        }
        for c in &mut self.crystals {
            c.age += 1;
        }

        // Advance the block grid: decay placed blocks / sources, and every
        // few ticks recompute fluid flow + resolve lava/water contacts.
        self.world.tick(&self.terrain);

        self.time_left -= DT;

        self.decide_match_end(&mut ev);
        if shaped {
            for i in 0..n {
                ev[i].shaping = self.shaping_potential(i) - phi_before[i];
            }
        }

        if cfg_.reward.aim_error_penalty != 0.0 {
            for i in 0..n {
                if self.players[i].alive() && !self.flying_out(i) {
                    ev[i].aim_error = self.nearest_enemy(i).map_or(0.0, |e| aim_error(&self.players[i], e));
                }
            }
        }

        // After the rewards, so being thrown around is not the policy's fault.
        self.throw_views(cfg_.random_turns_per_minute / 60.0 * DT);

        // Record this tick's public state for laggy observers to read back.
        for p in &mut self.players {
            p.push_snapshot();
        }
        for pr in &mut self.projectiles {
            pr.push_snapshot();
        }

        let obs: Vec<Observation> = (0..n).map(|i| observation::build(self, i, ev[i])).collect();

        if ev[0].done {
            self.randomize_spawns();
        }
        obs
    }

    /// Whether the way slot `i`'s movement keys push leads onto a block too high to
    /// walk up, so that only a jump gets there.
    fn step_ahead(&self, i: usize, a: &Action) -> bool {
        let p = &self.players[i];
        let key = |v: f32| if v.abs() > 0.25 { v.signum() } else { 0.0 };
        let (x, z) = (key(a.move_x), key(a.move_z));
        let len = x.hypot(z);
        if len == 0.0 {
            return false;
        }
        let (sin, cos) = p.yaw.sin_cos();
        let reach = STEP_LOOK_AHEAD / len;
        let ahead_x = p.pos.x + (x * cos - z * sin) * reach;
        let ahead_z = p.pos.z + (x * sin + z * cos) * reach;
        let from = p.pos.y.floor() as i32 + cfg().combat.block_ceiling as i32;
        let top = self.world.support_y(ahead_x.floor() as i32, ahead_z.floor() as i32, &self.terrain, from);
        (0.6..1.25).contains(&(top - p.pos.y))
    }

    /// Left-click: mine a placed block if the pickaxe is aimed at one, otherwise a
    /// melee swing. Not holding `attack` (or eating / mid-swap) clears any mining
    /// progress.
    fn click(&mut self, i: usize, action: &Action, ev: &mut [StepEvents]) {
        let p = &mut self.players[i];
        if !action.attack || p.eating() || p.swap_lockout > 0.0 {
            p.mining_cell = None;
            p.mining_progress = 0.0;
        } else if !self.mine_step(i) {
            let swing = combat::swing(i, &mut self.players, &self.crystals, &self.world, &self.terrain, ev);
            if swing.is_none() && action.click_air {
                self.players[i].time_since_last_attack = 0.0;
            }
            self.swings.extend(swing);
        }
    }

    /// Everybody's attacks that reach the server this tick. It takes them as they
    /// arrive, so neither team always goes first.
    fn land_swings(&mut self, ev: &mut [StepEvents]) {
        let (mut arrived, on_the_way): (Vec<Swing>, Vec<Swing>) =
            std::mem::take(&mut self.swings).into_iter().partition(|s| s.ticks_left == 0);
        self.swings = on_the_way;
        for s in &mut self.swings {
            s.ticks_left -= 1;
        }
        if self.rng.gen::<bool>() {
            arrived.reverse();
        }
        for s in arrived {
            match s.target {
                Target::Player(j) => combat::land(s, j, &mut self.players, &self.world, &self.terrain, ev),
                Target::Stab => spear::land_stab(&s, &mut self.players, &self.world, &self.terrain, ev),
                Target::Crystal(id) => self.hit_crystal(id, &s, ev),
            }
        }
    }

    /// Any hit sets a crystal off, however weak.
    fn hit_crystal(&mut self, id: u32, s: &Swing, ev: &mut [StepEvents]) {
        let Some(k) = self.crystals.iter().position(|c| c.id == id) else { return };
        let in_reach = self.crystals[k].hitbox().distance_to_point(s.eye) <= cfg().combat.server_interact_range;
        if self.players[s.attacker].alive() && in_reach {
            let crystal = self.crystals.swap_remove(k);
            self.explode(&Blast::deadly(crystal.pos, CRYSTAL_RADIUS, s.attacker), ev);
        }
    }

    /// An explosion hurts and pushes, then breaks blocks. Crystals it reaches are gone
    /// without exploding themselves.
    fn explode(&mut self, blast: &Blast, ev: &mut [StepEvents]) {
        explosion::hit_players(blast, &mut self.players, &self.world, &self.terrain, ev);
        if blast.is_deadly() {
            self.crystals.retain(|c| !blast.reaches(c.pos));
            explosion::break_blocks(blast, &mut self.world, &self.terrain, &mut self.rng);
        }
    }

    /// Uses of crystals and anchors that reach the server this tick.
    fn land_uses(&mut self, ev: &mut [StepEvents]) {
        for (ticks_left, i, what) in std::mem::take(&mut self.late_uses) {
            if ticks_left > 0 {
                self.late_uses.push((ticks_left - 1, i, what));
                continue;
            }
            match what {
                _ if !self.players[i].alive() => {}
                LateUse::PlaceCrystal(base) => {
                    if self.players[i].counts[Item::EndCrystal.index()] > 0 && self.crystal_fits(base) {
                        self.players[i].consume(Item::EndCrystal);
                        self.crystals.push(Crystal::on(base, self.next_crystal_id));
                        self.next_crystal_id = self.next_crystal_id.wrapping_add(1);
                    }
                }
                LateUse::Detonate(cell) => {
                    if self.world.anchor_charge(cell).is_some_and(|c| c > 0) {
                        self.world.mine_block(cell);
                        let (x, z) = cell.center_xz();
                        let center = Vec3::new(x, cell.y as f32 + 0.5, z);
                        self.explode(&Blast::deadly(center, ANCHOR_RADIUS, i), ev);
                    }
                }
            }
        }
    }

    fn crystal_fits(&self, base: Cell) -> bool {
        let space = crystal::needed_space(base);
        self.world.takes_crystal(base, &self.terrain)
            && !self.players.iter().any(|p| p.alive() && aabb_overlap(&Aabb::player_box(p.pos, p.hitbox_height()), &space))
            && !self.crystals.iter().any(|c| aabb_overlap(&c.hitbox(), &space))
    }

    /// The first solid block under player `i`'s crosshair, unless a player or crystal is in
    /// front of it: a click then goes to them.
    fn block_under_crosshair(&self, i: usize) -> Option<Cell> {
        let p = &self.players[i];
        let eye = Vec3::new(p.pos.x, p.pos.y + EYE_HEIGHT, p.pos.z);
        let look = look_direction(p.yaw, p.pitch);
        let (cell, t, _) = self.world.ray_hit(eye, look, cfg().combat.place_reach, &self.terrain)?;
        (!self.entity_in_front(i, eye, look, t)).then_some(cell)
    }

    fn entity_in_front(&self, i: usize, eye: Vec3, look: Vec3, block_distance: f32) -> bool {
        let reach = block_distance.min(cfg().combat.attack_reach);
        let hit = |hitbox: Aabb| hitbox.ray_intersect(eye, look).is_some_and(|t| t < reach);
        let me = &self.players[i];
        self.crystals.iter().any(|c| c.seen_by(me) && hit(c.hitbox()))
            || self.players.iter().enumerate().any(|(j, q)| j != i && q.alive() && hit(q.delayed_hitbox(me.delay_ms)))
    }

    /// Right-click on a respawn anchor: with a charge it explodes, unless the click adds
    /// more glowstone. `true` if that is what the click did.
    fn use_anchor(&mut self, i: usize) -> bool {
        let Some(cell) = self.block_under_crosshair(i) else { return false };
        let Some(charge) = self.world.anchor_charge(cell) else { return false };
        let p = &mut self.players[i];
        let charges = p.held == Item::Glowstone && p.counts[Item::Glowstone.index()] > 0 && charge < MAX_ANCHOR_CHARGE;
        if charge == 0 || charges {
            return false;
        }
        self.late_uses.push((half_trip_ticks(p.delay_ms), i, LateUse::Detonate(cell)));
        true
    }

    /// Score the hits that stayed unanswered. Runs before [`Self::score_combos`], which
    /// counts this tick's hits into `deflection.since_hit`.
    fn score_free_hits(&mut self, ev: &mut [StepEvents]) {
        for i in 0..ev.len() {
            if let Some((v, ticks)) = self.unanswered[i].take() {
                if ticks > 1 {
                    self.unanswered[i] = Some((v, ticks - 1));
                } else if !ev.iter().any(|e| e.full_hit_on == Some(i)) {
                    ev[i].free_hit += 1.0;
                    ev[v].free_hit -= 1.0;
                }
            }
            let enemy = ev[i].full_hit_on.filter(|&v| self.players[v].team != self.players[i].team);
            if let (Some(v), true) = (enemy, ev[i].charged_hit && self.deflection[i].since_hit >= FREE_HIT_TICKS) {
                self.unanswered[i] = Some((v, FREE_HIT_TICKS));
            }
        }
        for e in ev.iter() {
            if let Some(v) = e.full_hit_on {
                self.unanswered[v] = None;
            }
        }
    }

    /// Whether slot `i` is on its way out of a trade: in the air, out of the enemy's
    /// reach and flying away from it. A player may look where they are going then.
    fn flying_out(&self, i: usize) -> bool {
        let p = &self.players[i];
        !p.on_ground
            && self.nearest_enemy(i).is_some_and(|e| {
                let (dx, dz) = (e.pos.x - p.pos.x, e.pos.z - p.pos.z);
                dx.hypot(dz) > cfg().combat.attack_reach && p.vel.x * dx + p.vel.z * dz < 0.0
            })
    }

    /// Update every slot's hits-in-a-row from this tick's full melee hits and
    /// score the steps, and the deflections. A trade (both hit on the same tick) ends both combos.
    fn score_combos(&mut self, ev: &mut [StepEvents]) {
        let mut hit = vec![false; ev.len()];
        for e in ev.iter() {
            if let Some(v) = e.full_hit_on {
                hit[v] = true;
            }
        }
        for i in 0..ev.len() {
            let Some(v) = ev[i].full_hit_on else { continue };
            if !hit[i] && self.players[i].team != self.players[v].team {
                let steps = self.combo[i].min(MAX_COMBO_STEPS) as f32;
                ev[i].combo += steps;
                ev[v].combo -= steps;

                let d = &mut self.deflection[i];
                let followed_up = d.landed && d.since_hit < DEFLECT_FOLLOW_TICKS;
                // Only the first hit back is a deflection.
                d.landed = self.combo[i] == 0 && ev[i].sprint_hit && d.since_hit < DEFLECT_TICKS;
                let share = match (d.landed, followed_up) {
                    (true, _) => DEFLECT_FIRST_SHARE,
                    (_, true) => 1.0 - DEFLECT_FIRST_SHARE,
                    _ => 0.0,
                };
                ev[i].deflected += share;
                ev[v].deflected -= share;
                self.combo[i] += 1;
            }
        }
        for ((combo, deflection), hit) in self.combo.iter_mut().zip(&mut self.deflection).zip(hit) {
            if hit {
                *combo = 0;
                *deflection = Deflection { since_hit: 0, landed: false };
            } else {
                deflection.since_hit = deflection.since_hit.saturating_add(1);
            }
        }
    }

    /// A whole team down, or a timeout on total team HP + absorption: mark
    /// every slot's `done` / `won` / `lost`.
    #[allow(clippy::needless_range_loop)]
    fn decide_match_end(&self, ev: &mut [StepEvents]) {
        let (t0, t1) = (self.team_alive(0), self.team_alive(1));
        let mut winner: Option<u8> = None;
        let done = if !t0 || !t1 {
            winner = match (t0, t1) {
                (true, false) => Some(0),
                (false, true) => Some(1),
                _ => None,
            };
            true
        } else if self.time_left <= 0.0 {
            let team_hp = |team| -> f32 {
                self.team_range(team).map(|i| self.players[i].hp + self.players[i].absorption).sum()
            };
            let (hp0, hp1) = (team_hp(0), team_hp(1));
            winner = if hp0 > hp1 {
                Some(0)
            } else if hp1 > hp0 {
                Some(1)
            } else {
                None
            };
            true
        } else {
            false
        };
        if !done {
            return;
        }
        for i in 0..self.players.len() {
            ev[i].done = true;
            match winner {
                Some(w) if self.players[i].team == w => ev[i].won = true,
                Some(_) => ev[i].lost = true,
                None => {}
            }
        }
    }

    /// One tick of mining for player `i`: if they hold a pickaxe or axe and
    /// their eye ray is on a placed block within `place_reach`, advance the
    /// break progress and remove the block when it hits 1.0. Returns `true`
    /// if a block is being broken this tick (the caller then skips the melee
    /// swing). The floor and the arena wall are never valid targets -
    /// `raycast_mine_target` filters them out. The **wrong tool** for a block
    /// (a pickaxe on planks, an axe on stone) mines at speed 1.0 with no
    /// Efficiency, so it's far slower than the right one.
    fn mine_step(&mut self, i: usize) -> bool {
        let p = &self.players[i];
        if !matches!(p.held, Item::Pickaxe | Item::Axe) {
            return false;
        }
        let eye = Vec3::new(p.pos.x, p.pos.y + EYE_HEIGHT, p.pos.z);
        let look = look_direction(p.yaw, p.pitch);
        let target = self.world.raycast_mine_target(
            eye,
            look,
            cfg().combat.place_reach,
            &self.terrain,
        );
        let Some((cell, block)) = target else {
            let p = &mut self.players[i];
            p.mining_cell = None;
            p.mining_progress = 0.0;
            return false;
        };
        let c = &cfg().combat;
        let efficiency = if p.held == Item::Axe { p.gear.axe_efficiency } else { p.gear.efficiency };
        let speed = if block.mine_tool() == Some(p.held) {
            c.mine_correct_tool_speed + efficiency as f32 * c.mine_efficiency_speed_per_level
        } else {
            1.0 // wrong tool: hand speed, Efficiency doesn't help
        };
        let break_time = (block.mine_hardness() * c.mine_seconds_per_hardness / speed).max(DT);
        let p = &mut self.players[i];
        if p.mining_cell != Some(cell) {
            p.mining_cell = Some(cell);
            p.mining_progress = 0.0;
        }
        p.mining_progress += DT / break_time;
        if p.mining_progress >= 1.0 {
            p.mining_cell = None;
            p.mining_progress = 0.0;
            self.world.mine_block(cell);
        }
        true
    }

    /// A queued placeable lands in the empty cell against the face of the
    /// first block the player's eye ray hits within `place_reach` - one
    /// block per click, vanilla. Nothing in range, or the target cell
    /// overlapping a living player, -> nothing placed and the item is *not*
    /// consumed (matches vanilla `isUnobstructed`).
    fn place_from_item(&mut self, owner: usize, item: Item) {
        let slot = item.index();
        {
            let p = &self.players[owner];
            if p.counts[slot] == 0 || p.place_cooldown > 0.0 {
                return;
            }
        }
        let p = &self.players[owner];
        let eye = Vec3::new(p.pos.x, p.pos.y + EYE_HEIGHT, p.pos.z);
        let look = look_direction(p.yaw, p.pitch);
        if matches!(item, Item::EndCrystal | Item::Glowstone) {
            let Some(cell) = self.block_under_crosshair(owner) else { return };
            if item == Item::EndCrystal {
                if self.crystal_fits(cell) {
                    let ticks = half_trip_ticks(self.players[owner].delay_ms);
                    self.late_uses.push((ticks, owner, LateUse::PlaceCrystal(cell)));
                }
                return;
            }
            if self.world.charge_anchor(cell) {
                self.players[owner].consume(item);
                return;
            }
        }
        let is_bucket = matches!(item, Item::WaterBucket | Item::LavaBucket);
        let Some((target, _normal)) = self.world.raycast_place_target(
            eye,
            look,
            cfg().combat.place_reach,
            &self.terrain,
            is_bucket,
        ) else {
            return;
        };
        // A solid block / fluid source can't be placed into a living player.
        if !is_bucket || matches!(item, Item::LavaBucket) {
            let tbox = target.box_of();
            let blocked = self.players.iter().any(|q| {
                q.alive() && aabb_overlap(&Aabb::player_at(q.pos), &tbox)
            }) || self.crystals.iter().any(|c| aabb_overlap(&c.hitbox(), &tbox));
            if blocked {
                return;
            }
        }
        {
            let p = &mut self.players[owner];
            p.consume(item);
            p.place_cooldown = cfg().combat.place_cooldown_seconds;
        }
        match item {
            Item::Planks => self.world.place_block(target, Block::Planks, &self.terrain),
            Item::Obsidian => self.world.place_block(target, Block::Obsidian, &self.terrain),
            Item::Glowstone => self.world.place_block(target, Block::Glowstone, &self.terrain),
            Item::RespawnAnchor => self.world.place_block(target, Block::RespawnAnchor(0), &self.terrain),
            Item::Cobweb => self.world.place_block(target, Block::Cobweb, &self.terrain),
            Item::WaterBucket => self.world.place_source(FluidKind::Water, target, &self.terrain),
            Item::LavaBucket => self.world.place_source(FluidKind::Lava, target, &self.terrain),
            _ => {}
        }
    }
}

fn yaw_towards(from: Vec3, to: Vec3) -> f32 {
    let dx = to.x - from.x;
    let dz = to.z - from.z;
    (-dx).atan2(dz)
}

fn new_terrain(rng: &mut impl Rng) -> Terrain {
    if cfg().terrain_flat_only {
        Terrain::flat()
    } else {
        Terrain::random(rng)
    }
}

#[cfg(test)]
#[path = "kit_tests.rs"]
mod kit_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::Cell;
    use crate::kit::{HOTBAR_SLOTS, ITEM_COUNT};
    use crate::physics::ARENA_RADIUS;
    use crate::player::FULLY_CHARGED;

    fn noop() -> Action {
        Action::NOOP
    }
    fn attack_action() -> Action {
        Action { attack: true, ..Action::NOOP }
    }

    /// A test hotbar with every combat item at a known slot, so a test can
    /// say `sel(Item::Axe)` regardless of the process kit's real layout.
    const TEST_HOTBAR: [Item; HOTBAR_SLOTS] = [
        Item::Sword,
        Item::Axe,
        Item::Pickaxe,
        Item::Bow,
        Item::Crossbow,
        Item::Cobweb,
        Item::WaterBucket,
        Item::LavaBucket,
        Item::GoldenApple,
    ];
    /// The `TEST_HOTBAR` slot that holds `it`.
    fn sel(it: Item) -> usize {
        TEST_HOTBAR.iter().position(|&x| x == it).expect("item is in TEST_HOTBAR")
    }
    /// Put a player's selected slot on `it` without going through an action
    /// (models "already holding this, no same-tick switch").
    fn set_held(arena: &mut Arena, i: usize, it: Item) {
        arena.players[i].slot = sel(it);
        arena.players[i].held = it;
        arena.players[i].prev_held = it;
    }

    fn give_shield(p: &mut Player) {
        p.offhand = Item::Shield;
        p.counts[Item::Shield.index()] = 1;
    }

    fn duel(a_hp: f32, b_hp: f32) -> Arena {
        let l = loadout(cfg().kit);
        let mk = |team: u8, hp: f32, z: f32, yaw: f32| {
            let mut p = Player::new(team);
            p.hp = hp;
            p.pos = Vec3::new(0.0, 0.0, z);
            p.yaw = yaw;
            // Tests select items by a fixed known layout, not the kit's.
            p.hotbar = TEST_HOTBAR;
            p.slot = 0;
            p.held = Item::Sword;
            p.prev_held = Item::Sword;
            p.counts = l.counts;
            p.arrows = l.arrows;
            p.offhand = l.offhand;
            p.crossbow_loaded = l.crossbow_preloaded;
            p.gear = l.gear;
            p
        };
        Arena {
            players: vec![mk(0, a_hp, 0.0, 0.0), mk(1, b_hp, 1.0, std::f32::consts::PI)],
            projectiles: Vec::new(),
            swings: Vec::new(),
            crystals: Vec::new(),
            next_crystal_id: 0,
            late_uses: Vec::new(),
            world: BlockWorld::default(),
            time_left: cfg().match_time_seconds,
            terrain: Terrain::flat(),
            team_size: 1,
            rng: StdRng::seed_from_u64(42),
            collision_scratch: Vec::new(),
            prev_turn: vec![(0.0, 0.0); 2],
            prev_buttons: vec![[0; 5]; 2],
            strafe_avg: vec![0.0; 2],
            combo: vec![0; 2],
            unanswered: vec![None; 2],
            deflection: vec![Deflection::NONE; 2],
        }
    }

    /// Vanilla melee hit detection is client-side: a laggy attacker's swing
    /// lands where the target *was* on their screen, not where the server has
    /// it now. Same geometry with no latency is a clean miss.
    #[test]
    fn a_laggy_swing_lands_on_the_targets_stale_position() {
        use crate::player::MAX_DELAY_TICKS;
        let stale = Vec3::new(0.0, 0.0, 2.0); // dead ahead of the attacker
        let now = Vec3::new(5.0, 0.0, 2.0); // real position, well off the line

        // Drive `resolve_melee` directly so the swing geometry is fixed and
        // the ping is exactly what we set (no per-tick jitter / clamp).
        let hits_with_ping = |ping: f32| {
            let arena = duel(combat::MAX_HP, combat::MAX_HP);
            let mut players = arena.players;
            players[0].delay_ms = ping;
            players[1].pos = now;
            players[1].history.clear();
            // Older ticks: the target was dead ahead. Newest tick: it has
            // already moved to `now`.
            for i in 0..=MAX_DELAY_TICKS {
                let mut s = players[1].snapshot();
                s.pos = if i == MAX_DELAY_TICKS { now } else { stale };
                players[1].history.push_back(s);
            }
            let mut ev = vec![StepEvents::default(); 2];
            combat::resolve_melee(0, &mut players, &arena.world, &arena.terrain, &mut ev);
            ev[0].damage_dealt > 0.0
        };

        assert!(hits_with_ping(400.0), "a ~8-tick ping should hit the stale position");
        assert!(!hits_with_ping(0.0), "with no latency the same swing misses");
    }

    /// The server-side half of vanilla hit registration: the client may pick
    /// a target off its stale view, but if that target is now well beyond
    /// `server_interact_range` the server rejects the hit outright - the
    /// laggy attacker's screen lied.
    #[test]
    fn a_laggy_swing_whiffs_when_the_target_has_since_fled_out_of_server_range() {
        use crate::player::MAX_DELAY_TICKS;
        let stale = Vec3::new(0.0, 0.0, 2.0); // was dead ahead
        let gone = Vec3::new(10.0, 0.0, 2.0); // now ~10 blocks away, past 6.0

        let arena = duel(combat::MAX_HP, combat::MAX_HP);
        let mut players = arena.players;
        players[0].delay_ms = 400.0;
        players[1].pos = gone;
        players[1].history.clear();
        for i in 0..=MAX_DELAY_TICKS {
            let mut s = players[1].snapshot();
            s.pos = if i == MAX_DELAY_TICKS { gone } else { stale };
            players[1].history.push_back(s);
        }
        let mut ev = vec![StepEvents::default(); 2];
        combat::resolve_melee(0, &mut players, &arena.world, &arena.terrain, &mut ev);
        assert_eq!(ev[0].damage_dealt, 0.0, "server should reject the out-of-range hit");
        assert_eq!(players[1].hp, combat::MAX_HP, "target takes no damage");
        // The swing still consumed the attack charge (it happened client-side).
        assert_eq!(players[0].time_since_last_attack, 0.0);
    }

    #[test]
    fn raycast_hit_dead_ahead_deals_damage() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        let obs = arena.step(&[attack_action(), noop()]);
        assert!(obs[0].damage_dealt > 0.0);
        assert!(arena.players[1].hp < combat::MAX_HP);
    }

    #[test]
    fn raycast_misses_when_facing_away() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].yaw = std::f32::consts::PI;
        assert_eq!(arena.step(&[attack_action(), noop()])[0].damage_dealt, 0.0);
    }

    #[test]
    fn raycast_misses_beyond_reach() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[1].pos.z = cfg().combat.attack_reach + 1.5;
        assert_eq!(arena.step(&[attack_action(), noop()])[0].damage_dealt, 0.0);
    }

    #[test]
    fn iframes_stop_a_weaker_follow_up_hit() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.rng = StdRng::seed_from_u64(7);
        let first = arena.step(&[attack_action(), noop()]);
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        let second = arena.step(&[attack_action(), noop()]);
        assert!(first[0].damage_dealt > 0.0);
        assert_eq!(second[0].damage_dealt, 0.0);
    }

    #[test]
    fn raised_shield_blocks_a_frontal_hit() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        give_shield(&mut arena.players[1]); // the sword kit has none; the axe/uhc kits do
        let raise = Action { use_item: true, ..Action::NOOP };
        for _ in 0..6 {
            arena.step(&[noop(), raise]);
            arena.players[0].time_since_last_attack = FULLY_CHARGED;
        }
        assert!(arena.players[1].shield_up());
        let hp_before = arena.players[1].hp;
        let obs = arena.step(&[attack_action(), raise]);
        assert_eq!(obs[0].damage_dealt, 0.0, "frontal hit into a raised shield is blocked");
        assert_eq!(arena.players[1].hp, hp_before);
    }

    fn axe_arena() -> Arena {
        // Force the axe kit for these players regardless of process config.
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        for p in &mut arena.players {
            p.counts[Item::Axe.index()] = 1;
            p.counts[Item::Sword.index()] = 1;
            give_shield(p);
        }
        arena
    }

    /// Step with the given actions. Input latency is no longer simulated
    /// (vanilla client-authoritative movement), so this is just `step` - kept
    /// as a named helper the older tests still call.
    fn step_now(arena: &mut Arena, a0: Action, a1: Action) -> Vec<Observation> {
        arena.step(&[a0, a1])
    }

    #[test]
    fn an_axe_hit_disables_a_raised_shield() {
        let mut arena = axe_arena();
        let raise = Action { use_item: true, ..Action::NOOP };
        for _ in 0..6 {
            arena.step(&[noop(), raise]);
            arena.players[0].time_since_last_attack = FULLY_CHARGED;
        }
        assert!(arena.players[1].shield_up());
        // Already holding the axe (no same-tick switch), then swing.
        set_held(&mut arena, 0, Item::Axe);
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        step_now(&mut arena, Action { attack: true, slot: sel(Item::Axe), ..Action::NOOP }, raise);
        assert!(arena.players[1].shield_disabled_time > 0.0, "axe hit disabled the shield");
        assert!(!arena.players[1].shield_up(), "shield no longer blocks while disabled");
    }

    /// Vanilla `getSecondsToDisableBlocking` asks the item in hand, not the attributes the
    /// hit is resolved with.
    #[test]
    fn a_swapped_hit_disables_the_shield_only_with_the_axe_in_hand() {
        for (from, to) in [(Item::Sword, Item::Axe), (Item::Axe, Item::Sword)] {
            for slot in [sel(to), hotkey(to)] {
                let mut arena = axe_arena();
                let raise = Action { use_item: true, ..Action::NOOP };
                for _ in 0..6 {
                    arena.step(&[noop(), raise]);
                }
                assert!(arena.players[1].shield_up());
                set_held(&mut arena, 0, from);
                arena.players[0].time_since_last_attack = FULLY_CHARGED;
                step_now(&mut arena, Action { attack: true, slot, ..Action::NOOP }, raise);
                assert_eq!(arena.players[0].held, to);
                assert_eq!(arena.players[1].shield_disabled_time > 0.0, to == Item::Axe, "{from:?} -> {to:?}");
            }
        }
    }

    #[test]
    fn a_pending_swap_lockout_suppresses_the_attack_then_clears() {
        // The `modern` input order sets `swap_lockout` on a slot switch; this
        // exercises the `step` gate directly (config is process-wide, so the
        // input-order forcing itself is covered in config.rs's tests).
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        set_held(&mut arena, 0, Item::Sword);
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        // A real swap sets this *after* the per-tick decay, so seed it above
        // one tick's worth to survive this step's decay and still gate.
        arena.players[0].swap_lockout = 2.0 * DT;
        let locked = step_now(&mut arena, attack_action(), noop());
        assert_eq!(locked[0].damage_dealt, 0.0, "attack locked out on the swap tick");
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        let freed = step_now(&mut arena, attack_action(), noop());
        assert!(freed[0].damage_dealt > 0.0, "lockout cleared the next tick");
    }

    #[test]
    fn swapping_slots_drops_a_raised_shield() {
        let mut arena = axe_arena();
        set_held(&mut arena, 0, Item::Sword);
        let raise = Action { use_item: true, slot: sel(Item::Sword), ..Action::NOOP };
        for _ in 0..6 {
            step_now(&mut arena, raise, noop());
        }
        assert!(arena.players[0].shield_up(), "shield raised while holding the sword");
        // Switch to the axe with use still held: the shield must drop.
        step_now(
            &mut arena,
            Action { use_item: true, slot: sel(Item::Axe), ..Action::NOOP },
            noop(),
        );
        assert_eq!(arena.players[0].shield_time, 0.0, "the swap reset the shield raise");
        assert!(!arena.players[0].shield_up(), "shield no longer up after the swap");
    }

    #[test]
    fn selecting_an_empty_slot_gives_an_empty_hand() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].hotbar[5] = Item::Empty;
        // Land on the empty slot first (no same-tick switch), then swing.
        arena.players[0].slot = 5;
        arena.players[0].held = Item::Empty;
        arena.players[0].prev_held = Item::Empty;
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        let obs = step_now(
            &mut arena,
            Action { attack: true, slot: 5, ..Action::NOOP },
            noop(),
        );
        assert_eq!(arena.players[0].held, Item::Empty, "empty slot selected");
        assert!(obs[0].damage_dealt > 0.0, "an empty hand still lands a (weak) hit");
    }

    #[test]
    fn hotbar_observation_matches_the_kit_layout() {
        let mut arena = Arena::new(1);
        let obs = arena.step(&[noop(), noop()]);
        let layout = loadout(cfg().kit).hotbar;
        let seen: Vec<usize> = obs[0].hotbar.iter().map(|&x| x as usize).collect();
        let want: Vec<usize> = layout.iter().map(|it| it.index()).collect();
        assert_eq!(seen, want, "obs hotbar block == the kit's slot->item layout");
        assert_eq!(obs[0].self_slot as usize, loadout(cfg().kit).default_slot);
    }

    /// `slot` action `HOTBAR_SLOTS + item` hotkeys that item into the
    /// selected slot.
    fn hotkey(item: Item) -> usize {
        crate::kit::HOTBAR_SLOTS + item.index()
    }

    #[test]
    fn a_hotkey_brings_an_off_hotbar_item_into_the_selected_slot() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        // give the player a golden head and clear slot 0's item so the hotkey
        // has a clean target
        arena.players[0].counts[Item::GoldenHead.index()] = 2;
        arena.players[0].slot = 0;
        arena.players[0].hotbar[0] = Item::Empty;
        arena.players[0].held = Item::Empty;
        step_now(
            &mut arena,
            Action { slot: hotkey(Item::GoldenHead), ..Action::NOOP },
            noop(),
        );
        assert_eq!(arena.players[0].held, Item::GoldenHead, "hotkey'd into hand");
        assert_eq!(arena.players[0].hotbar[0], Item::GoldenHead);
        assert_eq!(arena.players[0].counts[Item::GoldenHead.index()], 2, "count untouched by a hotkey");
    }

    #[test]
    fn sneak_and_hold_use_drinks_a_splash_potion_without_throwing_it() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].counts[Item::SplashSpeed.index()] = 2;
        arena.players[0].slot = 0;
        arena.players[0].hotbar[0] = Item::SplashSpeed;
        arena.players[0].held = Item::SplashSpeed;
        let drink = Action { use_item: true, sneak: true, ..Action::NOOP };
        // Enough ticks to finish the ~1.6 s drink.
        let ticks = (cfg().combat.potion_drink_seconds / crate::physics::DT) as usize + 2;
        for _ in 0..ticks {
            arena.step(&[drink, noop()]);
        }
        assert!(arena.projectiles.is_empty(), "drinking never throws a potion");
        assert_eq!(arena.players[0].counts[Item::SplashSpeed.index()], 1, "one potion consumed");
        assert!(arena.players[0].effects.has(crate::effects::Effect::Speed), "the drinker got Speed");
    }

    #[test]
    fn plain_use_on_a_splash_potion_still_throws_it() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].counts[Item::SplashPoison.index()] = 1;
        arena.players[0].slot = 0;
        arena.players[0].hotbar[0] = Item::SplashPoison;
        arena.players[0].held = Item::SplashPoison;
        // The opponent is 1 block away, so the thrown potion breaks on impact
        // the same tick - check the effect landed rather than a live projectile.
        arena.step(&[Action { use_item: true, ..Action::NOOP }, noop()]);
        assert_eq!(arena.players[0].counts[Item::SplashPoison.index()], 0, "the potion was thrown");
        assert!(
            arena.players[1].effects.has(crate::effects::Effect::Poison),
            "the splashed opponent is poisoned"
        );
    }

    #[test]
    fn a_hotkey_for_an_unowned_item_is_a_noop() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].counts[Item::GoldenHead.index()] = 0;
        let before = arena.players[0].held;
        step_now(&mut arena, Action { slot: hotkey(Item::GoldenHead), ..Action::NOOP }, noop());
        assert_eq!(arena.players[0].held, before, "no golden head owned -> nothing happens");
    }

    #[test]
    fn a_hotkey_for_an_item_already_on_the_bar_swaps_the_two_slots() {
        let mut arena = axe_arena();
        // TEST_HOTBAR: slot 0 = Sword, slot 1 = Axe. Select slot 0, hotkey the
        // axe -> slots 0 and 1 trade contents.
        set_held(&mut arena, 0, Item::Sword);
        step_now(&mut arena, Action { slot: hotkey(Item::Axe), ..Action::NOOP }, noop());
        assert_eq!(arena.players[0].hotbar[0], Item::Axe);
        assert_eq!(arena.players[0].hotbar[1], Item::Sword);
        assert_eq!(arena.players[0].held, Item::Axe);
    }

    #[test]
    fn a_drawn_bow_fires_an_arrow_on_release() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        for p in &mut arena.players {
            p.counts[Item::Bow.index()] = 1;
            p.arrows = 6;
        }
        set_held(&mut arena, 0, Item::Bow);
        arena.players[0].pitch = -0.2; // arc it up so it doesn't instantly hit
        arena.players[1].pos.z = 40.0; // and put the target out past the arena
        let draw = Action { use_item: true, slot: sel(Item::Bow), ..Action::NOOP };
        for _ in 0..25 {
            step_now(&mut arena, draw, noop());
        }
        assert!(arena.projectiles.is_empty(), "still drawing, nothing fired");
        step_now(&mut arena, Action { slot: sel(Item::Bow), ..Action::NOOP }, noop()); // release
        assert_eq!(arena.players[0].arrows, 5, "one loose arrow consumed");
        assert_eq!(arena.projectiles.len(), 1, "the arrow is in flight");
    }

    #[test]
    fn eating_a_golden_apple_heals_and_grants_absorption() {
        let mut arena = duel(6.0, combat::MAX_HP);
        arena.players[0].counts[Item::GoldenApple.index()] = 2;
        set_held(&mut arena, 0, Item::GoldenApple);
        let eat = Action { use_item: true, slot: sel(Item::GoldenApple), ..Action::NOOP };
        let ticks = (cfg().combat.golden_apple_eat_seconds / DT).ceil() as usize + 2;
        for _ in 0..ticks {
            step_now(&mut arena, eat, noop());
        }
        assert!(arena.players[0].hp > 6.0, "golden apple healed");
        assert!(arena.players[0].absorption > 0.0, "golden apple gave absorption");
        assert_eq!(arena.players[0].counts[Item::GoldenApple.index()], 1, "one consumed");
    }

    #[test]
    fn a_placed_cobweb_slows_a_player_who_walks_into_it() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].counts[Item::Cobweb.index()] = 8;
        set_held(&mut arena, 0, Item::Cobweb);
        arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
        arena.players[0].yaw = 0.0;
        arena.players[0].pitch = 0.55; // aim at the ground a couple blocks ahead
        step_now(&mut arena, Action { use_item: true, slot: sel(Item::Cobweb), ..Action::NOOP }, noop());
        assert!(!arena.world.is_empty(), "a cobweb block was placed");
        // Sprint into it and check the velocity is crushed.
        set_held(&mut arena, 0, Item::Sword);
        let run = Action { move_z: 1.0, sprint: true, ..Action::NOOP };
        for _ in 0..12 {
            arena.step(&[run, noop()]);
        }
        assert!(arena.players[0].horizontal_speed() < 0.15, "cobweb crushed the player's speed");
    }

    /// Aim player 0's pickaxe/axe at a block one cell ahead and count the
    /// ticks to break it (`None` if it never breaks within `max_ticks`).
    fn ticks_to_mine(item: Item, block: crate::blocks::Block, max_ticks: usize) -> Option<usize> {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[1].pos = Vec3::new(0.0, 0.0, 40.0); // out of the way
        arena.players[0].pos = Vec3::new(0.5, 0.0, 0.5);
        arena.players[0].yaw = 0.0;
        arena.players[0].pitch = 0.62; // look down at the block a couple ahead
        set_held(&mut arena, 0, item);
        arena.players[0].gear.efficiency = 3;
        arena
            .world
            .place_block_for_test(crate::blocks::Cell::new(0, 0, 2), block);
        let mine = Action { attack: true, slot: sel(item), ..Action::NOOP };
        (0..max_ticks).find(|_| {
            arena.step(&[mine, noop()]);
            arena.world.is_empty()
        })
    }

    #[test]
    fn the_pickaxe_mines_stone_fast_but_never_the_terrain_floor() {
        // A straight-down ray finds no placed block, so holding attack at the
        // ground can never dig a hole in the terrain.
        let arena = duel(combat::MAX_HP, combat::MAX_HP);
        assert!(
            arena
                .world
                .raycast_mine_target(
                    Vec3::new(0.5, 1.62, 0.5),
                    Vec3::new(0.0, -1.0, 0.0),
                    4.5,
                    &arena.terrain,
                )
                .is_none(),
            "terrain floor is not mineable"
        );
        let t = ticks_to_mine(Item::Pickaxe, crate::blocks::Block::Stone, 40)
            .expect("Efficiency-3 pickaxe broke the stone");
        assert!(t < 15, "and it broke it quickly ({} ticks)", t + 1);
    }

    #[test]
    fn the_axe_breaks_planks_much_faster_than_the_pickaxe() {
        let axe = ticks_to_mine(Item::Axe, crate::blocks::Block::Planks, 200)
            .expect("the axe (correct tool) broke the planks");
        let pick = ticks_to_mine(Item::Pickaxe, crate::blocks::Block::Planks, 200)
            .expect("the pickaxe eventually broke the planks too");
        assert!(
            pick > axe * 4,
            "pickaxe on wood is the wrong tool: {pick} ticks vs the axe's {axe}"
        );
    }

    #[test]
    fn releasing_attack_resets_mining_progress() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[1].pos = Vec3::new(0.0, 0.0, 40.0);
        arena.players[0].pos = Vec3::new(0.5, 0.0, 0.5);
        arena.players[0].pitch = 0.62;
        set_held(&mut arena, 0, Item::Pickaxe);
        arena.players[0].gear.efficiency = 0; // slow, so one tick can't finish it
        arena
            .world
            .place_block_for_test(crate::blocks::Cell::new(0, 0, 2), crate::blocks::Block::Obsidian);
        let mine = Action { attack: true, slot: sel(Item::Pickaxe), ..Action::NOOP };
        arena.step(&[mine, noop()]);
        assert!(arena.players[0].mining_progress > 0.0, "started mining");
        arena.step(&[Action { slot: sel(Item::Pickaxe), ..Action::NOOP }, noop()]); // let go
        assert_eq!(arena.players[0].mining_progress, 0.0, "progress reset");
        assert!(!arena.world.is_empty(), "block still there");
    }

    #[test]
    fn a_water_bucket_makes_a_spreading_puddle_and_a_lava_bucket_meeting_it_makes_stone() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].pos = Vec3::new(0.0, 0.0, 20.0); // out of the way
        arena.players[1].pos = Vec3::new(0.0, 0.0, 24.0);
        let t = arena.terrain;
        arena.world.place_source(FluidKind::Water, crate::blocks::Cell::new(0, 0, 0), &t);
        for _ in 0..30 {
            arena.step(&[noop(), noop()]);
        }
        let water_cells = arena.world.iter_blocks().filter(|(_, b)| b.is_water()).count();
        assert!(water_cells > 2, "water spread to {water_cells} cells");

        arena.world.place_source(FluidKind::Lava, crate::blocks::Cell::new(3, 0, 0), &t);
        for _ in 0..60 {
            arena.step(&[noop(), noop()]);
        }
        let generated = arena.world.iter_blocks().any(|(_, b)| {
            matches!(
                b,
                crate::blocks::Block::Stone
                    | crate::blocks::Block::Cobblestone
                    | crate::blocks::Block::Obsidian
            )
        });
        assert!(generated, "lava meeting water generated a stone-family block");
    }

    #[test]
    fn one_bucket_click_places_one_source_ahead_not_underfoot() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].counts[Item::WaterBucket.index()] = 4;
        arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
        arena.players[0].yaw = 0.0;
        arena.players[0].pitch = 0.55; // aim at the ground a couple blocks ahead
        set_held(&mut arena, 0, Item::WaterBucket);
        step_now(
            &mut arena,
            Action { use_item: true, slot: sel(Item::WaterBucket), ..Action::NOOP },
            noop(),
        );
        for _ in 0..20 {
            arena.step(&[noop(), noop()]);
        }
        assert!(arena.world.iter_blocks().any(|(_, b)| b.is_water()), "a puddle appeared ahead");
    }

    #[test]
    fn determinism_holds() {
        let mut a1 = Arena::new(1234);
        let mut a2 = Arena::new(1234);
        let strafe = Action { move_x: 0.7, jump: true, ..Action::NOOP };
        for i in 0..40 {
            let acts = if i % 2 == 0 { [attack_action(), strafe] } else { [strafe, attack_action()] };
            let s1 = a1.step(&acts);
            let s2 = a2.step(&acts);
            assert_eq!(s1[0].self_hp, s2[0].self_hp, "step {i}");
        }
        assert_eq!(a1.players[0].pos.x, a2.players[0].pos.x);
    }

    #[test]
    fn fluid_spread_is_deterministic() {
        let mk = || {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].counts[Item::WaterBucket.index()] = 4;
            a.players[0].counts[Item::LavaBucket.index()] = 4;
            a.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
            a.players[0].pitch = 0.55; // aim at the ground ahead
            set_held(&mut a, 0, Item::WaterBucket);
            a
        };
        let (mut a1, mut a2) = (mk(), mk());
        let place_w = Action { use_item: true, slot: sel(Item::WaterBucket), ..Action::NOOP };
        for _ in 0..40 {
            let r1 = a1.step(&[place_w, noop()]);
            let r2 = a2.step(&[place_w, noop()]);
            assert_eq!(r1[0].self_hp, r2[0].self_hp);
        }
        let c1 = a1.world.iter_blocks().count();
        let c2 = a2.world.iter_blocks().count();
        assert_eq!(c1, c2, "fluid grid diverged ({c1} vs {c2})");
        assert!(c1 > 0);
    }

    #[test]
    fn players_cannot_leave_the_platform() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].pos = Vec3::new(ARENA_RADIUS * 5.0, 0.0, 0.0);
        arena.players[0].vel = Vec3::new(50.0, 0.0, 0.0);
        arena.step(&[noop(), noop()]);
        let r = (arena.players[0].pos.x.powi(2) + arena.players[0].pos.z.powi(2)).sqrt();
        assert!(r <= ARENA_RADIUS + 1e-3);
    }

    #[test]
    fn a_long_fall_deals_damage() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].pos.y = 12.0;
        arena.players[0].on_ground = false;
        let mut took = false;
        for _ in 0..120 {
            if arena.step(&[noop(), noop()])[0].damage_taken > 0.0 {
                took = true;
            }
        }
        assert!(took);
    }

    #[test]
    fn fall_damage_bypasses_armor_points_but_not_protection() {
        // Same fall, once with the kit's real Protection EPF and once with
        // none. Armor *points* (20, both cases) must not matter; the EPF run
        // must land strictly less damage, and both must be deterministic.
        let fall_dmg = |epf: f32| -> f32 {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].pos = Vec3::new(0.0, 20.0, 0.0);
            a.players[0].on_ground = false;
            a.players[0].armor.protection_epf = epf;
            let mut taken = 0.0;
            for _ in 0..120 {
                taken += a.step(&[noop(), noop()])[0].damage_taken;
            }
            taken
        };
        let bare = fall_dmg(0.0);
        let protected = fall_dmg(10.0); // 1 - 10/25 = 0.6
        assert!(bare > 0.0);
        assert!((protected - bare * 0.6).abs() < 1e-3, "EPF halves via 1-epf/25: {protected} vs {bare}");
        assert_eq!(fall_dmg(0.0), bare, "deterministic - no armor roll");
    }

    #[test]
    fn a_sprint_hit_ends_the_attackers_sprint() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].sprinting = true;
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        step_now(&mut arena, attack_action(), noop());
        assert!(!arena.players[0].sprinting, "sprint ends after a sprint-attack");
    }

    #[test]
    fn a_second_sprint_hit_needs_a_w_tap() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        let run = Action { move_z: 1.0, sprint: true, ..Action::NOOP };
        step_now(&mut arena, run, noop());
        assert!(arena.players[0].sprint_hit_ready());
        arena.players[0].time_since_last_attack = FULLY_CHARGED;
        step_now(&mut arena, Action { attack: true, ..run }, noop());
        assert!(arena.players[1].hp < combat::MAX_HP, "the hit landed");
        arena.players[1].pos = Vec3::new(8.0, 0.0, 0.0); // out of the way
        for _ in 0..20 {
            step_now(&mut arena, run, noop());
            assert!(arena.players[0].sprinting && !arena.players[0].sprint_hit_ready(), "still holding W");
        }
        let speed = |a: &Arena| a.players[0].vel.x.hypot(a.players[0].vel.z);
        let walking = speed(&arena);
        step_now(&mut arena, noop(), noop());
        step_now(&mut arena, run, noop());
        assert!(arena.players[0].sprint_hit_ready(), "W was let go for a tick");
        for _ in 0..10 {
            step_now(&mut arena, run, noop());
        }
        let ratio = speed(&arena) / walking;
        assert!((ratio - 1.3).abs() < 0.03, "only walked until the W-tap: {ratio}");
    }

    #[test]
    fn some_matches_start_looking_away_or_close() {
        let mut a = Arena::new(7);
        let (mut away, mut close) = (0, 0);
        for _ in 0..500 {
            a.randomize_spawns();
            close += (horizontal_dist(&a.players[0], &a.players[1]) < 13.0) as u32;
            away += a.players.iter().any(|p| p.pitch != 0.0) as u32;
        }
        // Either of two players, each with the default chance of 0.5.
        assert!((310..=440).contains(&away), "{away} of 500 (expected about 375)");
        assert!((160..=300).contains(&close), "{close} of 500 (expected about 230)");
    }

    #[test]
    fn a_start_below_a_step_needs_a_jump() {
        let mut a = Arena::new(3);
        let mut found = 0;
        for _ in 0..200 {
            a.randomize_spawns();
            let target = a.players[1].pos;
            let Some(spot) = spot_below_step(&a.terrain, target, 10.0, &mut a.rng) else { continue };
            found += 1;
            let walk = |a: &mut Arena, jump: bool| {
                let yaw = yaw_towards(spot, target);
                a.players[0].respawn(spot, yaw, &loadout(cfg().kit));
                (0..20).any(|_| {
                    step_now(a, Action { move_z: 1.0, jump, ..Action::NOOP }, noop());
                    a.players[0].on_ground && a.players[0].pos.y > spot.y
                })
            };
            assert!(!walk(&mut a, false), "walked up a block");
            assert!(walk(&mut a, true), "a jump didn't get it up");
        }
        assert!(found > 40, "only {found} of 200 (half the terrains are flat)");
    }

    #[test]
    fn looking_at_the_sky_does_not_help_with_an_enemy_behind() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        let error = |a: &Arena| aim_error(&a.players[0], &a.players[1]);
        let to_enemy = a.players[1].pos.z - a.players[0].pos.z;
        a.players[0].yaw = if to_enemy > 0.0 { 0.0 } else { std::f32::consts::PI };
        assert!(error(&a) < 0.2, "ahead: {}", error(&a));
        a.players[0].yaw += std::f32::consts::PI;
        let level = error(&a);
        assert!(level > 0.95, "behind: {level}");
        a.players[0].pitch = -1.4;
        assert!(error(&a) >= level - 0.01, "looking up: {}", error(&a));
    }

    #[test]
    fn views_are_thrown_around_as_often_as_configured() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        let mut count = |chance: f32| {
            (0..1000)
                .filter(|_| {
                    let before = a.players[0].yaw;
                    a.throw_views(chance);
                    a.players[0].yaw != before
                })
                .count()
        };
        assert_eq!(count(0.0), 0);
        let thrown = count(0.2);
        assert!((150..=250).contains(&thrown), "{thrown} of 1000 (expected about 200)");
    }

    #[test]
    fn strafing_one_way_costs_more_than_switching() {
        let cost = |flip_every: usize| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            for t in 0..200 {
                let side = if (t / flip_every) % 2 == 0 { 1.0 } else { -1.0 };
                a.step(&[Action { move_x: side, ..noop() }, noop()]);
            }
            assert_eq!(a.strafe_avg[1], 0.0, "no strafing is free");
            a.strafe_avg[0].abs()
        };
        assert!(cost(1000) > 0.95 && cost(10) < 0.2, "{} {}", cost(1000), cost(10));
        let r = crate::config::RewardConfig { strafe_bias_penalty: 0.5, ..Default::default() };
        assert_eq!(StepEvents { strafe_bias: 1.0, ..Default::default() }.reward_with(&r), -0.5);
    }

    #[test]
    fn crouching_slows_you_down() {
        let travel = |sneak: bool| {
            let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
            arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
            arena.players[0].yaw = 0.0;
            arena.players[1].pos = Vec3::new(30.0, 0.0, 0.0); // out of the way
            let a = Action { move_z: 1.0, sneak, ..Action::NOOP };
            for _ in 0..10 {
                arena.step(&[a, noop()]);
            }
            arena.players[0].pos.z
        };
        assert!(travel(true) < travel(false) * 0.6, "sneaking is much slower than walking");
    }

    #[test]
    fn a_crouched_target_is_shorter_and_harder_to_hit_high() {
        let hit_a_target = |crouched: bool| -> f32 {
            let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
            arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
            arena.players[0].yaw = 0.0;
            arena.players[0].pitch = 0.0; // level - grazes the head
            arena.players[1].pos = Vec3::new(0.0, 0.0, 2.0);
            arena.players[0].time_since_last_attack = FULLY_CHARGED;
            let defend = Action { sneak: crouched, ..Action::NOOP };
            step_now(&mut arena, noop(), defend); // the attacker has to see it
            step_now(&mut arena, attack_action(), defend)[0].damage_dealt
        };
        assert_eq!(hit_a_target(true), 0.0, "the level shot sails over the crouched target");
        assert!(hit_a_target(false) > 0.0, "and connects with them standing");
    }

    #[test]
    fn sneaking_will_not_walk_off_a_placed_block() {
        let end_state = |sneak: bool| -> (f32, f32) {
            let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
            arena.world.place_block_for_test(crate::blocks::Cell::new(0, 0, 0), crate::blocks::Block::Planks);
            arena.players[0].pos = Vec3::new(0.0, 1.0, 0.0); // on top of the block
            arena.players[0].on_ground = true;
            arena.players[0].yaw = 0.0;
            arena.players[1].pos = Vec3::new(30.0, 0.0, 0.0);
            let a = Action { move_z: 1.0, sneak, ..Action::NOOP };
            for _ in 0..30 {
                arena.step(&[a, noop()]);
            }
            (arena.players[0].pos.z, arena.players[0].pos.y)
        };
        let (_sz, sy) = end_state(true);
        let (wz, wy) = end_state(false);
        assert!(sy > 0.9, "sneaking kept the player on top of the block (y={sy})");
        assert!(wz > 1.0 && wy < 0.9, "without sneak they walk off and fall (z={wz} y={wy})");
    }

    #[test]
    fn landing_attacks_drain_saturation_then_food() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
        arena.players[0].yaw = 0.0;
        arena.players[0].saturation = 1.0;
        let food0 = arena.players[0].food;
        for _ in 0..120 {
            arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
            arena.players[0].time_since_last_attack = FULLY_CHARGED;
            arena.players[1].pos = Vec3::new(0.0, 0.0, 1.5); // stay in reach
            arena.players[1].vel = Vec3::ZERO;
            arena.players[1].hp = combat::MAX_HP; // never dies -> no spawn reset
            arena.players[1].hurt_time_left = 0.0;
            step_now(&mut arena, attack_action(), noop());
        }
        assert_eq!(arena.players[0].saturation, 0.0, "saturation spent first");
        assert!(arena.players[0].food < food0, "then food");
    }

    #[test]
    fn a_starving_player_cannot_start_sprinting() {
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].food = 4.0; // below min_food_to_sprint (6)
        let run = Action { move_z: 1.0, sprint: true, ..Action::NOOP };
        step_now(&mut arena, run, noop());
        assert!(!arena.players[0].sprinting);
    }

    #[test]
    fn no_critical_hit_while_in_water() {
        let dive_attack = |water: bool| -> bool {
            let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
            let t = arena.terrain;
            arena.players[0].pos = Vec3::new(0.0, 0.6, 0.0);
            arena.players[0].yaw = 0.0;
            arena.players[0].vel = Vec3::new(0.0, -0.3, 0.0);
            arena.players[0].fall_distance = 0.3;
            arena.players[0].on_ground = false;
            arena.players[0].pitch = 0.5; // look down at the target below
            arena.players[0].time_since_last_attack = FULLY_CHARGED;
            arena.players[1].pos = Vec3::new(0.0, 0.0, 1.2);
            let _ = t;
            if water {
                arena.world.place_block_for_test(crate::blocks::Cell::new(0, 0, 0), crate::blocks::Block::Water(0));
            }
            step_now(&mut arena, attack_action(), noop())[0].swept
        };
        // in water: the would-be crit falls back to Sweep (swept flag set);
        // out of water: it's a Critical (swept flag clear).
        assert!(dive_attack(true), "in water -> not a crit");
        assert!(!dive_attack(false), "out of water -> crit");
    }

    #[test]
    fn a_cobweb_negates_fall_damage() {
        let fall_into = |cobweb: bool| -> f32 {
            let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
            let t = arena.terrain;
            arena.players[0].pos = Vec3::new(0.0, 8.0, 0.0);
            arena.players[0].on_ground = false;
            if cobweb {
                for y in 0..5 {
                    arena.world.place_block(crate::blocks::Cell::new(0, y, 0), crate::blocks::Block::Cobweb, &t);
                }
            }
            let mut taken = 0.0;
            for _ in 0..80 {
                taken += arena.step(&[noop(), noop()])[0].damage_taken;
            }
            taken
        };
        assert!(fall_into(false) > 0.0, "a bare fall hurts");
        assert_eq!(fall_into(true), 0.0, "falling through cobweb doesn't");
    }

    #[test]
    fn a_submerged_player_sinks_slowly_and_swims_up_on_jump() {
        let fill = |arena: &mut Arena| {
            for y in 0..8 {
                arena.world.place_block_for_test(crate::blocks::Cell::new(0, y, 0), crate::blocks::Block::Water(0));
            }
        };
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].pos = Vec3::new(0.0, 4.0, 0.0);
        arena.players[0].on_ground = false;
        arena.players[1].pos = Vec3::new(6.0, 0.0, 0.0);
        let free_fall = {
            let mut a2 = duel(combat::MAX_HP, combat::MAX_HP);
            a2.players[0].pos = Vec3::new(0.0, 4.0, 0.0);
            a2.players[0].on_ground = false;
            a2.players[1].pos = Vec3::new(6.0, 0.0, 0.0);
            for _ in 0..4 {
                a2.step(&[noop(), noop()]);
            }
            4.0 - a2.players[0].pos.y
        };
        let y0 = arena.players[0].pos.y;
        for _ in 0..4 {
            fill(&mut arena);
            arena.step(&[noop(), noop()]);
        }
        let sank = y0 - arena.players[0].pos.y;
        assert!(sank > 0.0 && sank < free_fall * 0.5, "sinks far slower than a free fall: {sank} vs {free_fall}");

        let y1 = arena.players[0].pos.y;
        for _ in 0..6 {
            fill(&mut arena);
            arena.step(&[Action { jump: true, ..Action::NOOP }, noop()]);
        }
        assert!(arena.players[0].pos.y > y1, "holding jump swims up");
    }

    #[test]
    fn a_golden_apple_regenerates_over_time_not_instantly() {
        let mut arena = duel(6.0, combat::MAX_HP);
        arena.players[0].counts[Item::GoldenApple.index()] = 2;
        set_held(&mut arena, 0, Item::GoldenApple);
        let eat = Action { use_item: true, slot: sel(Item::GoldenApple), ..Action::NOOP };
        let ticks = (cfg().combat.golden_apple_eat_seconds / DT).ceil() as usize + 1;
        for _ in 0..ticks {
            step_now(&mut arena, eat, noop());
        }
        assert!((arena.players[0].hp - 6.0).abs() < 0.5, "no instant heal on finishing the apple");
        assert!(arena.players[0].absorption > 0.0, "absorption is immediate though");
        for _ in 0..120 {
            step_now(&mut arena, noop(), noop());
        }
        assert!(arena.players[0].hp > 8.0, "the HP came back via regen over time");
    }

    #[test]
    fn timeout_awards_the_higher_total_hp_team() {
        let mut arena = duel(combat::MAX_HP, 5.0);
        arena.time_left = DT * 0.5;
        let obs = arena.step(&[noop(), noop()]);
        assert!(obs[0].won && obs[1].lost);
    }

    #[test]
    fn arena_resets_after_a_match() {
        let mut arena = duel(combat::MAX_HP, 0.5);
        arena.step(&[attack_action(), noop()]);
        assert_eq!(arena.players[0].hp, combat::MAX_HP);
        assert_eq!(arena.time_left, cfg().match_time_seconds);
    }

    #[test]
    fn a_laggy_observer_sees_a_moving_enemy_in_its_past() {
        // Player 1 sprints in a straight line; player 0 has a high ping and
        // player 2 (fresh) a near-zero one. The laggy view must trail behind.
        let mut arena = duel(combat::MAX_HP, combat::MAX_HP);
        arena.players[0].base_ping_ms = 100.0;
        arena.players[1].base_ping_ms = 100.0;
        arena.players[0].pos = Vec3::new(0.0, 0.0, 0.0);
        arena.players[1].pos = Vec3::new(0.0, 0.0, 3.0);
        arena.players[1].yaw = 0.0;
        let run = Action { move_z: 1.0, sprint: true, ..Action::NOOP };
        let mut obs = arena.step(&[noop(), run]);
        for _ in 0..20 {
            obs = arena.step(&[noop(), run]);
        }
        let seen_z = obs[0].enemies[0].rel_z; // enemy z relative to still player 0
        let true_z = arena.players[1].pos.z;
        assert!(
            seen_z + 0.3 < true_z,
            "laggy view (rel_z {seen_z}) trails the true enemy z {true_z}"
        );
    }

    #[test]
    fn observation_slot_counts_match_config() {
        let arena = duel(combat::MAX_HP, combat::MAX_HP);
        let obs = observation::build(&arena, 0, StepEvents::default());
        assert_eq!(obs.enemies.len(), cfg().max_observed_enemies);
        assert_eq!(obs.teammates.len(), cfg().max_observed_teammates);
        assert_eq!(obs.projectiles.len(), cfg().max_observed_projectiles);
        assert_eq!(obs.block_view.len(), cfg().block_view_size * cfg().block_view_size);
        assert_eq!(obs.inventory.len(), ITEM_COUNT - 1);
    }

    fn shaping_cfg() -> crate::config::RewardConfig {
        crate::config::RewardConfig { approach_per_block: 0.1, aim_bonus: 0.5, draw_penalty: 3.0, ..Default::default() }
    }

    #[test]
    fn shaping_potential_rises_when_closer_and_when_facing() {
        let r = shaping_cfg();
        let arena = duel(combat::MAX_HP, combat::MAX_HP);
        let (mut me, mut enemy) = (arena.players[0].clone(), arena.players[1].clone());
        me.yaw = 0.0; // looks +z, toward the enemy at z=1
        me.pitch = 0.0;
        enemy.pos = Vec3::new(0.0, 0.0, 6.0);
        let far = potential(&r, &me, &enemy);
        enemy.pos = Vec3::new(0.0, 0.0, 2.0);
        let near = potential(&r, &me, &enemy);
        assert!(near > far, "closing 4 blocks raises phi ({far} -> {near})");
        me.yaw = std::f32::consts::PI; // turned away
        assert!(potential(&r, &me, &enemy) < near, "facing away lowers phi");
        assert_eq!(potential(&Default::default(), &me, &enemy), 0.0, "off by default");
    }

    #[test]
    fn shaping_and_draw_penalty_enter_the_reward_only_when_configured() {
        let r = shaping_cfg();
        let ev = StepEvents { shaping: 0.25, done: true, ..Default::default() };
        assert_eq!(ev.reward_with(&r), 0.25 - 3.0, "a done step with no winner is a draw");
        let win = StepEvents { done: true, won: true, ..Default::default() };
        assert_eq!(win.reward_with(&r), r.win, "a win is not a draw");
        let mid = StepEvents { shaping: 0.25, ..Default::default() };
        assert_eq!(mid.reward_with(&r), 0.25, "no draw penalty mid-match");
        assert_eq!(StepEvents { done: true, ..Default::default() }.reward_with(&Default::default()), 0.0);
    }

    #[test]
    fn human_likeness_penalties_charge_spinning_shaking_and_wasted_swings() {
        let r = crate::config::RewardConfig {
            turn_penalty: 0.5,
            turn_jerk_penalty: 0.25,
            aim_error_penalty: 2.0,
            swing_waste_penalty: 1.0,
            ..Default::default()
        };
        let ev = StepEvents { turn: 0.2, turn_jerk: 0.4, aim_error: 0.5, swing_waste: 1.0, ..Default::default() };
        assert!((ev.reward_with(&r) + 0.1 + 0.1 + 1.0 + 1.0).abs() < 1e-6);
        assert_eq!(ev.reward_with(&Default::default()), 0.0, "off by default");
    }

    #[test]
    fn fidgeting_counts_presses_releases_and_held_buttons() {
        let still = buttons(&noop());
        let strafe = |x: f32| buttons(&Action { move_x: x, ..noop() });
        let jump = buttons(&Action { jump: true, ..noop() });
        assert_eq!(fidget(still, still), 0.0);
        assert_eq!(fidget(still, jump), 1.25, "a press");
        assert_eq!(fidget(jump, jump), 0.25, "holding");
        assert_eq!(fidget(jump, still), 1.0, "a release");
        assert_eq!(fidget(strafe(1.0), strafe(-1.0)), 1.0, "a strafe reversal");
        assert_eq!(fidget(strafe(1.0), strafe(0.5)), 0.0, "steady strafing is free");
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.step(&[Action { jump: true, ..noop() }, noop()]);
        assert_eq!(a.prev_buttons, vec![jump, still]);
    }

    #[test]
    fn a_combo_pays_more_per_hit_until_the_victim_hits_back() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        let mut tick = |hits: [Option<usize>; 2]| {
            let mut ev = vec![StepEvents::default(); 2];
            ev[0].full_hit_on = hits[0];
            ev[1].full_hit_on = hits[1];
            a.score_combos(&mut ev);
            (ev[0].combo, ev[1].combo)
        };
        let hit = [Some(1), None];
        assert_eq!([tick(hit), tick(hit), tick(hit)], [(0.0, 0.0), (1.0, -1.0), (2.0, -2.0)]);
        assert_eq!([tick(hit), tick(hit)], [(3.0, -3.0), (3.0, -3.0)], "capped");
        assert_eq!(tick([None, Some(0)]), (0.0, 0.0), "hit back");
        assert_eq!(tick(hit), (0.0, 0.0), "starts over");
        assert_eq!(tick([Some(1), Some(0)]), (0.0, 0.0), "a trade");
        assert_eq!(tick(hit), (0.0, 0.0), "a trade ends the combo");
        let r = crate::config::RewardConfig { combo_bonus: 0.5, ..Default::default() };
        assert_eq!(StepEvents { combo: 2.0, ..Default::default() }.reward_with(&r), 1.0);
    }

    #[test]
    fn a_free_hit_pays_only_without_a_hit_back() {
        // Player 0 hits on tick 20, player 1 on `answer`: what the match paid player 0.
        let play = |answer: Option<u32>, charged: bool| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            (0..60).fold(0.0, |sum, t| {
                let mut ev = [StepEvents::default(); 2];
                if t == 20 {
                    ev[0] = StepEvents { full_hit_on: Some(1), charged_hit: charged, ..Default::default() };
                }
                if Some(t) == answer {
                    ev[1] = StepEvents { full_hit_on: Some(0), ..Default::default() };
                }
                a.score_free_hits(&mut ev);
                a.score_combos(&mut ev);
                assert_eq!(ev[0].free_hit, -ev[1].free_hit);
                sum + ev[0].free_hit
            })
        };
        assert_eq!(play(None, true), 1.0);
        assert_eq!(play(None, false), 0.0, "a weak hit isn't one");
        for answer in [12, 16, 20, 24, 28] {
            assert_eq!(play(Some(answer), true), 0.0, "traded with the hit on tick {answer}");
        }
        for answer in [11, 29] {
            assert_eq!(play(Some(answer), true), 1.0, "the hit on tick {answer} is another exchange");
        }
        let r = crate::config::RewardConfig { free_hit_bonus: 0.5, ..Default::default() };
        assert_eq!(StepEvents { free_hit: 1.0, ..Default::default() }.reward_with(&r), 0.5);
    }

    #[test]
    fn sprint_sweeps_and_weak_hits_have_their_own_price() {
        let hit = |charge: f32, spent: bool| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].time_since_last_attack = charge;
            a.players[0].sprinting = spent;
            a.players[0].sprint_spent = spent;
            let run = Action { move_z: 1.0, sprint: spent, attack: true, ..Action::NOOP };
            let mut ev = [StepEvents::default(); 2];
            a.click(0, &run, &mut ev);
            assert!(ev[0].swept);
            (ev[0].weak, ev[0].sprint_sweep)
        };
        assert_eq!(hit(FULLY_CHARGED, true), (false, true));
        assert_eq!(hit(FULLY_CHARGED, false), (false, false));
        assert_eq!(hit(0.1, true), (true, false));

        let price = |weak, sprint_sweep, r: &crate::config::RewardConfig| {
            -StepEvents { swept: true, weak, sprint_sweep, ..Default::default() }.reward_with(r)
        };
        let mut r = crate::config::RewardConfig { sweep_penalty: 0.5, ..Default::default() };
        assert_eq!([price(true, false, &r), price(false, true, &r), price(false, false, &r)], [0.5; 3]);
        (r.sprint_sweep_penalty, r.weak_hit_penalty) = (Some(0.0), Some(0.25));
        assert_eq!([price(true, false, &r), price(false, true, &r), price(false, false, &r)], [0.25, 0.0, 0.5]);
    }

    #[test]
    fn a_chase_sweep_needs_an_enemy_who_backs_off() {
        let hit = |away: f32, spent: bool| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[1].vel.z = away * (a.players[1].pos.z - a.players[0].pos.z).signum();
            a.players[0].time_since_last_attack = FULLY_CHARGED;
            (a.players[0].sprinting, a.players[0].sprint_spent) = (true, spent);
            let mut ev = [StepEvents::default(); 2];
            a.click(0, &Action { move_z: 1.0, sprint: true, attack: true, ..Action::NOOP }, &mut ev);
            ev[0].chase_sweep
        };
        assert!(hit(0.1, true));
        assert!(!hit(-0.1, true), "running in");
        assert!(!hit(0.0, true), "standing");
        assert!(!hit(0.1, false), "a sprint hit");
        let r = crate::config::RewardConfig { chase_sweep_bonus: 0.5, ..Default::default() };
        assert_eq!(StepEvents { chase_sweep: true, ..Default::default() }.reward_with(&r), 0.5);
    }

    #[test]
    fn holding_w_in_a_chase_gives_a_sprint_sweep() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut sweeps = 0;
        for _ in 0..50 {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[1].pos.z = a.players[0].pos.z + 2.4 * (a.players[1].pos.z - a.players[0].pos.z).signum();
            put_in_chase(&mut a.players[0], true, &mut rng);
            put_in_chase(&mut a.players[1], false, &mut rng);
            let run = Action { move_z: 1.0, sprint: true, ..Action::NOOP };
            let back = Action { move_z: -1.0, ..Action::NOOP };
            for _ in 0..12 {
                let ready = a.players[0].time_since_last_attack > 0.6;
                let mut ev = [StepEvents::default(); 2];
                if ready {
                    a.click(0, &Action { attack: true, ..run }, &mut ev);
                    sweeps += ev[0].chase_sweep as u32;
                    break;
                }
                a.step(&[run, back]);
            }
        }
        assert!(sweeps > 40, "only {sweeps} of 50");
    }

    #[test]
    fn a_fly_out_may_look_away() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        let toward = a.players[1].pos.z - a.players[0].pos.z;
        a.players[0].pos.z -= 4.0 * toward.signum();
        a.players[0].vel.z = -0.3 * toward.signum();
        assert!(!a.flying_out(0), "on the ground");
        a.players[0].on_ground = false;
        assert!(a.flying_out(0));
        a.players[0].vel.z *= -1.0;
        assert!(!a.flying_out(0), "flying in");
    }

    #[test]
    fn mid_fight_starts_differ_and_face_the_enemy() {
        let mut rng = StdRng::seed_from_u64(3);
        let (mut air, mut running) = (0, 0);
        for _ in 0..200 {
            let mut p = duel(combat::MAX_HP, combat::MAX_HP).players.swap_remove(0);
            let (yaw, ground) = (p.yaw, p.pos.y);
            put_mid_fight(&mut p, &mut rng);
            assert_eq!(p.yaw, yaw);
            assert_eq!(p.on_ground, p.pos.y == ground);
            assert!((0.4 * combat::MAX_HP..=combat::MAX_HP).contains(&p.hp));
            air += !p.on_ground as u32;
            running += p.sprinting as u32;
        }
        assert!((60..140).contains(&air) && (60..140).contains(&running), "{air} {running}");
    }

    #[test]
    fn a_deflection_pays_a_share_and_the_rest_when_another_hit_follows() {
        // Player 1 hits first; player 0 answers after `wait` quiet ticks, then hits again
        // `gap` quiet ticks later. Returns what each of player 0's two hits scored.
        let play = |wait: usize, gap: usize, sprint_hit: bool, hit_between: bool| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            let mut tick = |hits: [Option<usize>; 2]| {
                let mut ev = hits.map(|h| StepEvents { full_hit_on: h, sprint_hit, ..Default::default() });
                a.score_combos(&mut ev);
                assert_eq!(ev[0].deflected, -ev[1].deflected);
                ev[0].deflected
            };
            tick([None, Some(0)]);
            (0..wait).for_each(|_| assert_eq!(tick([None, None]), 0.0));
            let first = tick([Some(1), None]);
            (0..gap).for_each(|_| assert_eq!(tick([None, None]), 0.0));
            if hit_between {
                tick([None, Some(0)]);
            }
            let second = tick([Some(1), None]);
            assert!(hit_between || tick([Some(1), None]) == 0.0, "a longer combo isn't another deflection");
            (first, second)
        };
        let (first, rest) = (DEFLECT_FIRST_SHARE, 1.0 - DEFLECT_FIRST_SHARE);
        assert_eq!(play(5, 10, true, false), (first, rest));
        assert_eq!(play(5, 10, false, false), (0.0, 0.0), "not a sprint hit");
        assert_eq!(play(DEFLECT_TICKS as usize, 10, true, false), (0.0, 0.0), "too late");
        assert_eq!(play(5, 40, true, false), (first, 0.0), "the second hit is a new fight");
        assert_eq!(play(5, 10, true, true).0, first, "the enemy hit back");
        let r = crate::config::RewardConfig { deflect_bonus: 0.5, ..Default::default() };
        assert_eq!(StepEvents { deflected: 1.0, ..Default::default() }.reward_with(&r), 0.5);
    }

    #[test]
    fn only_a_real_sprint_hit_deflects() {
        for sprinting in [true, false] {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.step(&[noop(), noop()]);
            a.players[0].time_since_last_attack = FULLY_CHARGED;
            a.players[0].sprinting = sprinting;
            a.deflection[0].since_hit = 3;
            let run = Action { move_z: 1.0, sprint: sprinting, attack: true, ..Action::NOOP };
            a.step(&[run, noop()]);
            assert!(a.players[1].hp < combat::MAX_HP, "the hit landed");
            assert_eq!(a.deflection[0].landed, sprinting);
            assert_eq!(a.deflection[1].since_hit, 0, "the victim's clock starts");
        }
    }

    #[test]
    fn only_a_critical_hit_earns_the_crit_bonus() {
        let r = crate::config::RewardConfig { crit_bonus: 0.5, ..Default::default() };
        assert_eq!(StepEvents { crit: true, ..Default::default() }.reward_with(&r), 0.5);
        assert_eq!(StepEvents::default().reward_with(&r), 0.0);
    }

    #[test]
    fn a_jump_costs_once_per_leap() {
        let r = crate::config::RewardConfig { jump_penalty: 0.5, ..Default::default() };
        assert_eq!(StepEvents { jumped: true, ..Default::default() }.reward_with(&r), -0.5);
        let mut p = duel(combat::MAX_HP, combat::MAX_HP).players.remove(0);
        let jump = Action { jump: true, ..noop() };
        p.on_ground = true;
        player::apply_input(&mut p, &jump);
        assert!(!p.on_ground, "jumping leaves the ground in the same tick, which is what `jumped` checks");
    }

    #[test]
    fn a_jump_reset_is_free_and_cancels_knockback() {
        // Player 1 runs at player 0, is sprint hit, and jumps `wait` ticks after it.
        // Returns whether that jump cost something and how far back it ended up.
        let play = |wait: usize| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.step(&[noop(), noop()]);
            let run = Action { move_z: 1.0, sprint: true, ..Action::NOOP };
            for p in &mut a.players {
                p.sprinting = true;
                p.time_since_last_attack = FULLY_CHARGED;
            }
            a.step(&[Action { attack: true, ..run }, run]);
            assert!(a.players[1].hp < combat::MAX_HP && a.players[1].knocked);
            let z = a.players[1].pos.z;
            for tick in 0..10 {
                a.step(&[noop(), Action { jump: tick == wait, ..run }]);
                assert!(!a.players[1].knocked, "only on the tick after the hit");
            }
            (a.players[1].pos.z - z).abs()
        };
        assert!(play(0) < 0.6 * play(99), "{} vs {}", play(0), play(99));
    }

    #[test]
    fn only_a_jump_that_climbs_a_step_is_free() {
        let ahead = |distance: f32, act: Action| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].pos = Vec3::new(0.5, 0.0, 0.5);
            a.players[0].yaw = 0.0;
            a.world.place_block_for_test(Cell::new(0, 0, 1), Block::Planks);
            a.players[0].pos.z = 1.0 - distance;
            a.step_ahead(0, &act)
        };
        let forward = Action { move_z: 1.0, ..noop() };
        assert!(ahead(0.3, forward));
        assert!(!ahead(0.9, forward), "too far away");
        assert!(!ahead(0.3, Action { move_z: -1.0, ..noop() }), "walking away from it");
        assert!(!ahead(0.3, noop()), "standing still");
    }

    #[test]
    fn movement_works_like_keys() {
        let speed = |x: f32| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            let before = a.players[0].pos;
            for _ in 0..5 {
                a.step(&[Action { move_z: x, ..noop() }, noop()]);
            }
            let now = a.players[0].pos;
            (now.x - before.x).hypot(now.z - before.z)
        };
        assert_eq!(speed(0.2), 0.0, "below the dead zone");
        assert!(speed(0.3) > 0.3);
        assert_eq!(speed(0.3), speed(1.0), "a key is on or off");
    }

    #[test]
    fn a_swing_is_wasted_when_it_misses_or_is_uncharged() {
        let swing = |yaw: f32, charge: f32| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].yaw = yaw;
            a.players[0].time_since_last_attack = charge;
            let mut ev = vec![StepEvents::default(); 2];
            combat::resolve_melee(0, &mut a.players, &a.world, &a.terrain, &mut ev);
            ev[0].swing_waste
        };
        assert_eq!(swing(std::f32::consts::PI, 10.0), 1.0, "facing away hits nobody");
        assert_eq!(swing(0.0, 10.0), 0.0, "a charged hit wastes nothing");
        assert!(swing(0.0, 0.05) > 0.5, "a spam click is mostly wasted");
    }

    #[test]
    fn attacking_thin_air_keeps_the_sword_charged() {
        let charge_after = |yaw: f32| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].yaw = yaw;
            a.players[0].time_since_last_attack = 10.0;
            let mut ev = vec![StepEvents::default(); 2];
            combat::resolve_melee(0, &mut a.players, &a.world, &a.terrain, &mut ev);
            a.players[0].time_since_last_attack
        };
        assert_eq!(charge_after(std::f32::consts::PI), 10.0, "the live clients don't click at nothing");
        assert_eq!(charge_after(0.0), 0.0, "a hit uses the charge");
    }

    #[test]
    fn a_person_who_clicks_at_thin_air_loses_the_charge() {
        let charge_after = |click_air: bool, yaw: f32| {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].yaw = yaw;
            a.players[0].time_since_last_attack = 10.0;
            let ev = a.step(&[Action { click_air, ..attack_action() }, noop()]);
            (a.players[0].time_since_last_attack < 1.0, ev[0].damage_dealt > 0.0)
        };
        assert!(!charge_after(false, std::f32::consts::PI).0, "a policy keeps it");
        assert_eq!(charge_after(true, std::f32::consts::PI), (true, false));
        assert!(charge_after(true, 0.0).0, "a hit costs it either way");
    }

    #[test]
    fn looking_at_the_sky_is_no_better_aim_at_an_enemy_behind() {
        let r = crate::config::RewardConfig { aim_bonus: 1.0, ..Default::default() };
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.players[0].yaw += std::f32::consts::PI;
        let level = potential(&r, &a.players[0], &a.players[1]);
        a.players[0].pitch = -1.4;
        assert!(potential(&r, &a.players[0], &a.players[1]) <= level + 1e-3);
    }

    #[test]
    fn a_steady_turn_has_no_jerk_but_a_reversal_does() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        let turn = |d: f32| Action { yaw_delta: d, ..noop() };
        a.step(&[turn(0.1), noop()]);
        assert!((a.prev_turn[0].0 - 0.1).abs() < 1e-5);
        a.step(&[turn(-0.1), noop()]);
        assert!((a.prev_turn[0].0 + 0.1).abs() < 1e-5);
        assert!(aim_error(&a.players[0], &a.players[1]) < 0.2, "still facing the enemy");
    }

    #[test]
    fn an_enemy_dead_ahead_is_observed_straight_ahead_at_every_yaw() {
        for i in 0..16 {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            let yaw = i as f32 * std::f32::consts::PI / 8.0;
            a.players[0].yaw = yaw;
            let (fwd, right) = (a.players[0].forward(), a.players[0].right());
            a.players[1].pos = Vec3::new(fwd.x * 4.0, 0.0, fwd.z * 4.0);
            let mut before = a.players[1].snapshot();
            before.pos.x -= right.x;
            before.pos.z -= right.z;
            a.players[1].history.push_back(before);
            a.players[0].vel = Vec3::new(fwd.x, 0.0, fwd.z);
            for p in &mut a.players {
                p.push_snapshot();
            }
            a.players[0].delay_ms = 0.0;
            let obs = observation::build(&a, 0, StepEvents::default());
            let e = &obs.enemies[0];
            assert!(e.rel_x.abs() < 1e-4 && (e.rel_z - 4.0).abs() < 1e-4, "yaw {yaw}: ({}, {})", e.rel_x, e.rel_z);
            let speed = crate::physics::GROUND_DRAG;
            assert!((e.vel_x - speed).abs() < 1e-4 && e.vel_z.abs() < 1e-4, "strafing right");
            assert!((obs.self_vel_z - 1.0).abs() < 1e-4 && obs.self_vel_x.abs() < 1e-4, "running forward");
        }
    }

    // The numbers in the next tests were recorded on a real 26.4.1 server.

    /// Per-tick (sideways or forward, up) moves of player `i` over `ticks` ticks.
    fn moves(a: &mut Arena, i: usize, acts: [Action; 2], ticks: usize) -> Vec<(f32, f32)> {
        (0..ticks)
            .map(|_| {
                let from = a.players[i].pos;
                a.step(&acts);
                let to = a.players[i].pos;
                ((to.x - from.x).hypot(to.z - from.z), to.y - from.y)
            })
            .collect()
    }

    fn assert_moves(got: &[(f32, f32)], along: &[f32], up: &[f32]) {
        for (k, g) in got.iter().enumerate() {
            assert!((g.0 - along[k]).abs() < 0.006 && (g.1 - up[k]).abs() < 0.002, "tick {k}: {got:?}");
        }
    }

    #[test]
    fn a_jump_is_as_high_and_long_as_on_a_real_server() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.players[1].pos = Vec3::new(8.0, 0.0, 0.0);
        let ups = moves(&mut a, 0, [Action { jump: true, ..Action::NOOP }, noop()], 12);
        let mut height = 0.0;
        let heights: Vec<f32> = ups.iter().map(|m| { height += m.1; height }).collect();
        let top = heights.iter().fold(0.0f32, |t, &h| t.max(h));
        assert!((top - 1.252).abs() < 0.001, "{top}");
        assert!(heights[10] > 0.05 && heights[11].abs() < 1e-4, "lands on the 12th tick: {heights:?}");
    }

    #[test]
    fn running_speeds_match_a_real_server() {
        for (x, sprint, speed) in [(0.0, false, 0.216), (1.0, false, 0.220), (0.0, true, 0.2806), (1.0, true, 0.286)] {
            let mut a = duel(combat::MAX_HP, combat::MAX_HP);
            a.players[0].pos = Vec3::new(0.0, 0.0, -8.0);
            a.players[1].pos = Vec3::new(0.0, 0.0, 9.0);
            let m = moves(&mut a, 0, [Action { move_x: x, move_z: 1.0, sprint, ..Action::NOOP }, noop()], 20);
            assert!((m[19].0 - speed).abs() < 0.001, "x {x}, sprint {sprint}: {}", m[19].0);
        }
    }

    /// Player 0 hits player 1, who then does nothing.
    fn hit(sprint: bool, victim: impl Fn(&mut Player)) -> Arena {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.step(&[noop(), noop()]); // standing players have a little downward speed
        victim(&mut a.players[1]);
        let run = Action { move_z: 1.0, sprint, attack: true, ..Action::NOOP };
        a.players[0].time_since_last_attack = FULLY_CHARGED;
        a.players[0].sprinting = sprint;
        a.step(&[run, noop()]);
        assert!(a.players[1].hp < combat::MAX_HP, "the hit landed");
        a
    }

    #[test]
    fn knockback_carries_as_far_as_on_a_real_server() {
        let up = [0.4, 0.314, 0.228, 0.146, 0.065, -0.015, -0.093, -0.17];
        let along = [0.7, 0.382, 0.348, 0.317, 0.288, 0.262, 0.238, 0.217];
        // The sprint push follows the attacker's look, the other one the line between them.
        let m = moves(&mut hit(true, |_| {}), 1, [noop(), noop()], 8);
        assert_moves(&m, &along, &up);

        let m = moves(&mut hit(false, |_| {}), 1, [noop(), noop()], 2);
        assert_moves(&m, &[0.4, 0.218], &[0.361, 0.275]);
    }

    #[test]
    fn knockback_replaces_the_running_speed() {
        let away = |vel_z: f32| hit(true, |p| p.vel.z = vel_z).players[1].vel;
        assert_eq!(away(0.0).z, away(-0.15).z);
    }

    #[test]
    fn a_trade_treats_both_sides_alike() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.step(&[noop(), noop()]);
        let run = Action { move_z: 1.0, sprint: true, attack: true, ..Action::NOOP };
        for p in &mut a.players {
            p.time_since_last_attack = FULLY_CHARGED;
            p.sprinting = true;
        }
        a.step(&[run, run]);
        let (p, q) = (&a.players[0], &a.players[1]);
        assert!(p.hp < combat::MAX_HP && (p.hp - q.hp).abs() < 1e-5);
        assert!((p.vel.z + q.vel.z).abs() < 1e-4, "{:?} {:?}", p.vel, q.vel);
    }

    #[test]
    fn overlapping_players_push_softly() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.players[0].pos = Vec3::ZERO;
        a.players[1].pos = Vec3::new(0.0, 0.0, 0.3);
        a.step(&[noop(), noop()]);
        a.step(&[noop(), noop()]);
        let gap = a.players[1].pos.z - a.players[0].pos.z;
        assert!(gap > 0.3 && gap < 0.4, "pushed a little, not thrown apart: {gap}");
    }

    /// Two players with these pings; player 0 sprint hits player 1 on the first tick.
    /// Returns the ticks after which player 1 lost health and got the knockback.
    fn hit_with_pings(pings: [f32; 2]) -> (usize, usize) {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        for (p, ping) in a.players.iter_mut().zip(pings) {
            p.base_ping_ms = ping;
            p.delay_ms = ping;
        }
        a.players[0].time_since_last_attack = FULLY_CHARGED;
        a.players[0].sprinting = true;
        let (mut hurt, mut pushed) = (None, None);
        for tick in 0..12 {
            a.step(&[if tick == 0 { attack_action() } else { noop() }, noop()]);
            assert!(tick > 0 || !a.players[0].sprinting, "the attacker's own sprint ends at once");
            if a.players[1].hp < combat::MAX_HP {
                hurt.get_or_insert(tick);
            }
            if a.players[1].vel.z.abs() > 0.3 {
                pushed.get_or_insert(tick);
            }
        }
        (hurt.expect("the hit landed"), pushed.expect("knocked back"))
    }

    #[test]
    fn a_hit_and_its_knockback_take_half_a_ping_each() {
        assert_eq!(hit_with_pings([5.0, 5.0]), (0, 0));
        assert_eq!(hit_with_pings([200.0, 5.0]), (2, 2), "the attack is late");
        assert_eq!(hit_with_pings([5.0, 200.0]), (0, 2), "the knockback is late");
        assert_eq!(hit_with_pings([200.0, 200.0]), (2, 4));
    }

    #[test]
    fn a_lag_spike_freezes_the_view_and_then_catches_up() {
        let mut p = Player::new(0);
        p.base_ping_ms = 50.0;
        p.delay_ms = 50.0;
        p.roll_latency(0.0, Some((200.0, 6)));
        let mut seen = vec![p.delay_ms];
        for _ in 0..6 {
            p.roll_latency(0.0, None);
            seen.push(p.delay_ms);
        }
        assert_eq!(seen, [100.0, 150.0, 200.0, 250.0, 250.0, 250.0, 50.0], "one tick older per tick");
        assert_eq!(p.ping_ms, 50.0, "the reported ping doesn't show it");
    }

    #[test]
    fn your_own_health_is_seen_when_the_server_tells_you() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.players[1].base_ping_ms = 200.0;
        a.players[1].delay_ms = 200.0;
        for _ in 0..5 {
            a.step(&[noop(), noop()]);
        }
        a.players[0].time_since_last_attack = FULLY_CHARGED;
        let seen: Vec<bool> = (0..4)
            .map(|k| a.step(&[if k == 0 { attack_action() } else { noop() }, noop()])[1].self_hp < combat::MAX_HP)
            .collect();
        assert_eq!(seen, [false, false, true, true]);
    }

    #[test]
    fn most_pings_are_20_to_50_and_none_above_90() {
        let mut rng = StdRng::seed_from_u64(3);
        let pings: Vec<f32> = (0..10_000).map(|_| roll_ping(&mut rng)).collect();
        assert!(pings.iter().all(|p| (5.0..=90.0).contains(p)));
        for (share, from, to) in PING_BANDS {
            let got = pings.iter().filter(|p| (from..to).contains(*p)).count() as f32 / 10_000.0;
            assert!((got - share).abs() < 0.02, "{from} to {to} ms: {got}");
        }
    }

    #[test]
    fn a_hit_starts_the_damage_timer_the_attacker_sees() {
        let mut a = duel(combat::MAX_HP, combat::MAX_HP);
        a.players[0].time_since_last_attack = FULLY_CHARGED;
        let seen: Vec<f32> = (0..12)
            .map(|k| a.step(&[if k == 0 { attack_action() } else { noop() }, noop()])[0].enemies[0].hurt)
            .collect();
        assert_eq!(seen[0], 1.0);
        assert!((seen[10] - 0.5).abs() < 1e-5, "{seen:?}");
        assert!(seen.windows(2).all(|w| w[1] < w[0]), "{seen:?}");
    }
}
