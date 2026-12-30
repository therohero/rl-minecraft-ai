//! In-flight arrows and crossbow bolts: spawning from a released bow /
//! fired crossbow, per-tick ballistic flight (gravity + drag), swept-ray
//! collision against players and blocks, damage through armour / shields /
//! i-frames, Piercing, and knockback. Splash potions, ender pearls and wind charges
//! share the flight and do their own thing where they hit.

use std::collections::VecDeque;

use rand::rngs::StdRng;
use rand::Rng;

use crate::arena::StepEvents;
use crate::blocks::BlockWorld;
use crate::combat::{self, Damage};
use crate::config::cfg;
use crate::crystal::Crystal;
use crate::effects::Effect;
use crate::explosion::{Blast, CRYSTAL_RADIUS};
use crate::kit::Item;
use crate::physics::{look_direction, Aabb, Vec3, DT, EYE_HEIGHT};
use crate::player::{delay_back, Player, MAX_DELAY_TICKS};
use crate::terrain::Terrain;

/// What kind of projectile this is - arrows and thrown splash potions share
/// the ballistic flight loop but resolve their impact completely differently.
#[derive(Clone, Copy)]
pub enum ProjectileKind {
    Arrow,
    /// A thrown splash potion: on the first solid/entity contact it breaks
    /// and applies `effect` (at `amplifier`) to every player within
    /// `cfg().combat.splash_radius`, scaled by distance.
    SplashPotion { effect: Effect, amplifier: u8 },
    /// Takes its owner to where it was a tick before it hit.
    EnderPearl,
    /// Flies straight and bursts, see `Blast::wind_charge`.
    WindCharge,
}

impl ProjectileKind {
    /// How dangerous it is, for the observation: 1 arrow, 2 potion, 3 pearl, 4 wind charge.
    pub fn wire_id(self) -> f32 {
        match self {
            ProjectileKind::Arrow => 1.0,
            ProjectileKind::SplashPotion { .. } => 2.0,
            ProjectileKind::EnderPearl => 3.0,
            ProjectileKind::WindCharge => 4.0,
        }
    }
}

/// A shot the policy queued this tick (a released bow / fired crossbow),
/// consumed by `Arena::step` which owns the projectile list.
#[derive(Clone, Copy)]
pub struct PendingShot {
    pub speed: f32,
    /// Damage-per-unit-of-speed (vanilla `AbstractArrow::baseDamage`, 2.0,
    /// plus any Power bonus). Impact damage is `ceil(speed_at_impact * this)`.
    pub base_damage: f32,
    pub piercing: i32,
    pub crossbow: bool,
    /// Flame (bow): the arrow ignites the player it hits.
    pub flame: bool,
    /// Punch (bow): extra knockback levels on hit.
    pub punch: u32,
}

#[derive(Clone)]
pub struct Projectile {
    pub kind: ProjectileKind,
    pub pos: Vec3,
    pub vel: Vec3,
    pub owner: usize,
    pub owner_team: u8,
    /// Damage-per-unit-of-speed; the hit reads the arrow's *current* speed,
    /// so a drag-slowed long shot lands softer (vanilla behaviour).
    pub base_damage: f32,
    pub piercing_left: i32,
    /// Flame (bow): the arrow ignites the player it hits.
    pub flame: bool,
    /// Punch (bow): extra knockback levels applied on hit.
    pub punch: u32,
    /// Tipped with Slow Falling.
    slow_falling: bool,
    pub hit: Vec<usize>,
    pub life_ticks: u32,
    /// Last `MAX_DELAY_TICKS + 1` (pos, vel) snapshots so a laggy observer
    /// sees the arrow where it was, not where it is (newest last).
    pub history: VecDeque<(Vec3, Vec3)>,
}

impl Projectile {
    pub(crate) fn push_snapshot(&mut self) {
        self.history.push_back((self.pos, self.vel));
        while self.history.len() > MAX_DELAY_TICKS + 1 {
            self.history.pop_front();
        }
    }

    /// (pos, vel) as seen by an observer with `observer_ping_ms` of latency.
    pub(crate) fn delayed_view(&self, observer_ping_ms: f32) -> (Vec3, Vec3) {
        if self.history.is_empty() {
            return (self.pos, self.vel);
        }
        let back = delay_back(self.history.len(), observer_ping_ms);
        self.history[self.history.len() - 1 - back]
    }
}

/// Vanilla `RandomSource::triangle(mode, deviation)` =
/// `mode + deviation * (rand() - rand())` - a symmetric triangular distribution.
fn triangle(rng: &mut StdRng, deviation: f32) -> f32 {
    deviation * (rng.gen::<f32>() - rng.gen::<f32>())
}

/// Spawn a projectile from `shooter`'s eye for a queued `shot`, consuming
/// the arrow / crossbow charge. A no-op if a bow shot has no ammo left.
pub(crate) fn spawn(
    projectiles: &mut Vec<Projectile>,
    shooter: &mut Player,
    owner: usize,
    shot: PendingShot,
    rng: &mut StdRng,
) {
    if shot.crossbow {
        shooter.crossbow_loaded = false;
    } else if shooter.arrows == 0 {
        return;
    } else {
        shooter.arrows -= 1;
    }
    // Multishot adds an arrow 10 degrees to either side.
    let fan: &[f32] = if shot.crossbow && shooter.gear.multishot { &[0.0, -10.0, 10.0] } else { &[0.0] };
    // Vanilla `AbstractArrow::shoot`: normalized aim + a per-axis triangular
    // deviation of `0.0172275 * inaccuracy`, then scaled by speed.
    let spread = 0.0172275 * cfg().combat.projectile_inaccuracy;
    for turn in fan {
        let dir = look_direction(shooter.yaw + turn.to_radians(), shooter.pitch);
        let aim = Vec3::new(
            dir.x + triangle(rng, spread),
            dir.y + triangle(rng, spread),
            dir.z + triangle(rng, spread),
        );
        projectiles.push(Projectile {
            base_damage: shot.base_damage,
            piercing_left: shot.piercing,
            flame: shot.flame,
            punch: shot.punch,
            slow_falling: shooter.gear.slow_falling_arrows,
            ..launch(ProjectileKind::Arrow, shooter, owner, aim, shot.speed)
        });
    }
}

/// A projectile leaving `shooter`'s eye along `aim`. Vanilla
/// `Projectile::shootFromRotation` inherits the shooter's motion - horizontally always,
/// vertically only while the shooter is airborne.
fn launch(kind: ProjectileKind, shooter: &Player, owner: usize, aim: Vec3, speed: f32) -> Projectile {
    let fall = if shooter.on_ground { 0.0 } else { shooter.vel.y };
    Projectile {
        kind,
        pos: Vec3::new(shooter.pos.x, shooter.pos.y + EYE_HEIGHT, shooter.pos.z),
        vel: Vec3::new(
            aim.x * speed + shooter.vel.x,
            aim.y * speed + fall,
            aim.z * speed + shooter.vel.z,
        ),
        owner,
        owner_team: shooter.team,
        base_damage: 0.0,
        piercing_left: 0,
        flame: false,
        punch: 0,
        slow_falling: false,
        hit: Vec::new(),
        life_ticks: 0,
        history: VecDeque::new(),
    }
}

/// Launch speed of an ender pearl or wind charge, and seconds until the next one.
const THROW_SPEED: f32 = 1.5;
pub(crate) const PEARL_COOLDOWN: f32 = 1.0;
pub(crate) const WIND_CHARGE_COOLDOWN: f32 = 0.5;
/// Splash potions are thrown this much higher than the thrower looks.
const POTION_LOB: f32 = 20.0;

/// Throw a splash potion, ender pearl or wind charge, consuming one. A no-op if none are
/// left or `item` can't be thrown.
pub(crate) fn throw_item(projectiles: &mut Vec<Projectile>, thrower: &mut Player, owner: usize, item: Item) {
    if thrower.counts[item.index()] == 0 {
        return;
    }
    let mut aim = look_direction(thrower.yaw, thrower.pitch);
    let (kind, speed) = match item {
        Item::EnderPearl => {
            thrower.pearl_cooldown = PEARL_COOLDOWN;
            (ProjectileKind::EnderPearl, THROW_SPEED)
        }
        Item::WindCharge => {
            thrower.wind_cooldown = WIND_CHARGE_COOLDOWN;
            (ProjectileKind::WindCharge, THROW_SPEED)
        }
        _ => {
            let Some((effect, amplifier)) = Effect::from_splash_item(item) else { return };
            aim.y = -(thrower.pitch - POTION_LOB.to_radians()).sin();
            let len = aim.length();
            aim = Vec3::new(aim.x / len, aim.y / len, aim.z / len);
            (ProjectileKind::SplashPotion { effect, amplifier }, cfg().combat.splash_potion_speed)
        }
    };
    projectiles.push(launch(kind, thrower, owner, aim, speed));
    thrower.consume(item);
}

/// Apply a broken splash potion's `effect` at `center` to every living
/// player, with vanilla linear distance falloff over `splash_radius`.
fn apply_splash(
    effect: Effect,
    amplifier: u8,
    center: Vec3,
    owner: usize,
    owner_team: u8,
    players: &mut [Player],
    ev: &mut [StepEvents],
) {
    let c = &cfg().combat;
    let radius = c.splash_radius.max(1e-3);
    let ff = cfg().friendly_fire;
    for j in 0..players.len() {
        if !players[j].alive() {
            continue;
        }
        let dist = Aabb::player_box(players[j].pos, players[j].hitbox_height()).distance_to_point(center);
        if dist > radius {
            continue;
        }
        let scale = 1.0 - dist / radius; // 1 at the centre, 0 at the edge

        let same_team = players[j].team == owner_team;
        let is_self = j == owner;
        // A harmful effect on an ally is gated by friendly fire; on yourself
        // it always lands (vanilla - you eat your own splash).
        if !effect.is_beneficial() && same_team && !is_self && !ff {
            continue;
        }

        if effect.is_instant() {
            let mag = effect.instant_magnitude(amplifier) * scale;
            if effect == Effect::InstantHealth {
                players[j].heal(mag);
            } else {
                combat::hurt_by(owner, j, mag, Damage::Magic, players, ev);
            }
        } else {
            let ticks = (effect.splash_seconds() * scale / DT) as u32;
            players[j].effects.apply(effect, amplifier, ticks);
        }
    }
}

/// Advance every projectile one tick and resolve any hits. Dead projectiles
/// (grounded, off-platform, expired, spent) are removed. Returns the explosions they set
/// off: wind charges, and crystals hit by arrows (which are taken out of `crystals`).
#[allow(clippy::needless_range_loop)]
pub(crate) fn step_all(
    projectiles: &mut Vec<Projectile>,
    players: &mut [Player],
    crystals: &mut Vec<Crystal>,
    world: &BlockWorld,
    terrain: &Terrain,
    ev: &mut [StepEvents],
) -> Vec<Blast> {
    let mut blasts = Vec::new();
    let n = players.len();
    let c = &cfg().combat;
    let arena_r = cfg().arena_radius + 2.0;
    let mut idx = 0;
    while idx < projectiles.len() {
        let (grav, drag) = match projectiles[idx].kind {
            ProjectileKind::Arrow => (c.arrow_gravity, c.arrow_drag),
            ProjectileKind::SplashPotion { .. } => (c.splash_potion_gravity, c.splash_potion_drag),
            ProjectileKind::EnderPearl => (0.03, 0.99),
            ProjectileKind::WindCharge => (0.0, 1.0),
        };
        let (old, new_pos) = {
            let pr = &mut projectiles[idx];
            pr.vel.y -= grav;
            pr.vel.x *= drag;
            pr.vel.y *= drag;
            pr.vel.z *= drag;
            let old = pr.pos;
            pr.pos = Vec3::new(pr.pos.x + pr.vel.x, pr.pos.y + pr.vel.y, pr.pos.z + pr.vel.z);
            pr.life_ticks += 1;
            (old, pr.pos)
        };
        let seg = Vec3::new(new_pos.x - old.x, new_pos.y - old.y, new_pos.z - old.z);

        // Terrain / placed block in the way / arena bounds / lifetime.
        let r2 = new_pos.x * new_pos.x + new_pos.z * new_pos.z;
        let mut dead = world.is_solid_cell(crate::blocks::Cell::of(new_pos), terrain)
            || r2 > arena_r * arena_r
            || projectiles[idx].life_ticks > 200
            || world.ray_blocked(old, seg, 1.0, terrain);

        let at = |t: f32| Vec3::new(old.x + seg.x * t, old.y + seg.y * t, old.z + seg.z * t);

        // Everything but an arrow is gone after the first thing it touches.
        if !matches!(projectiles[idx].kind, ProjectileKind::Arrow) {
            let owner = projectiles[idx].owner;
            let hit = (0..n)
                .filter(|&j| j != owner && players[j].alive())
                .filter_map(|j| {
                    let t = Aabb::player_at(players[j].pos).inflate(0.3).ray_intersect(old, seg)?;
                    (t <= 1.0 && !world.ray_blocked(old, seg, t, terrain)).then_some((j, t))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if hit.is_none() && !dead {
                idx += 1;
                continue;
            }
            let pr = projectiles.swap_remove(idx);
            let wall = world.ray_hit(old, seg, 1.0, terrain);
            let point = match (hit, wall) {
                (Some((_, t)), _) | (None, Some((_, t, _))) => at(t),
                _ => old,
            };
            match pr.kind {
                ProjectileKind::SplashPotion { effect, amplifier } => {
                    apply_splash(effect, amplifier, point, owner, pr.owner_team, players, ev);
                }
                ProjectileKind::EnderPearl if players[owner].alive() => {
                    let hurt = players[owner].teleport(old);
                    let p = &mut players[owner];
                    let height = p.hitbox_height();
                    crate::collision::push_out_of_solids(&mut p.pos, &mut p.vel, height, world, terrain);
                    ev[owner].damage_taken += hurt.lost;
                }
                ProjectileKind::WindCharge => {
                    if let Some((j, _)) = hit {
                        let hurt = combat::hurt_by(owner, j, 1.0, Damage::Projectile, players, ev);
                        let speed = seg.horizontal_length();
                        if hurt.full && speed > 1e-4 {
                            combat::knock_back(&mut players[j], &[(c.base_knockback, seg.x / speed, seg.z / speed)]);
                        }
                        blasts.push(Blast::wind_charge(point, owner));
                    } else if let Some((_, _, n)) = wall {
                        let out = Vec3::new(point.x + 0.25 * n.x, point.y + 0.25 * n.y, point.z + 0.25 * n.z);
                        blasts.push(Blast::wind_charge(out, owner));
                    }
                }
                _ => {}
            }
            continue;
        }

        let struck = crystals.iter().position(|c| {
            c.hitbox().inflate(0.3).ray_intersect(old, seg).is_some_and(|t| t <= 1.0 && !world.ray_blocked(old, seg, t, terrain))
        });
        if let Some(k) = struck {
            let crystal = crystals.swap_remove(k);
            blasts.push(Blast::deadly(crystal.pos, CRYSTAL_RADIUS, projectiles[idx].owner));
            projectiles.swap_remove(idx);
            continue;
        }

        if !dead {
            // Nearest player the segment enters this tick.
            let owner = projectiles[idx].owner;
            let mut best: Option<(usize, f32)> = None;
            for j in 0..n {
                if j == owner || !players[j].alive() || projectiles[idx].hit.contains(&j) {
                    continue;
                }
                let box_j = Aabb::player_at(players[j].pos).inflate(0.3);
                if let Some(t) = box_j.ray_intersect(old, seg) {
                    if t <= 1.0 && best.is_none_or(|(_, bt)| t < bt) {
                        best = Some((j, t));
                    }
                }
            }
            if let Some((j, _)) = best {
                let v = projectiles[idx].vel;
                let speed = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
                let pr_dmg = (speed * projectiles[idx].base_damage).ceil().max(0.0);
                let same_team = players[j].team == projectiles[idx].owner_team;
                if !same_team || cfg().friendly_fire {
                    // Shields catch arrows within the frontal arc too.
                    let src = projectiles[idx].pos;
                    let arrow_from = Vec3::new(src.x - seg.x, src.y - seg.y, src.z - seg.z);
                    let blocked = combat::shield_blocks(&players[j].target_state(), arrow_from);
                    let raw = if blocked { pr_dmg * (1.0 - c.shield_damage_block) } else { pr_dmg };
                    let hurt = combat::hurt_by(owner, j, raw, Damage::Projectile, players, ev);
                    if hurt.landed {
                        // Flame (bow): the arrow ignites the target.
                        if projectiles[idx].flame {
                            players[j].burn_time_left = players[j].burn_time_left.max(c.flame_seconds);
                        }
                        if projectiles[idx].slow_falling {
                            players[j].effects.apply(Effect::SlowFalling, 0, SLOW_FALLING_ARROW_TICKS);
                        }
                        if !blocked {
                            // Base arrow knockback + Punch, scaled by the
                            // target's Knockback Resistance.
                            let punch = projectiles[idx].punch as f32 * c.punch_knockback_per_level;
                            let resist = (1.0 - players[j].armor.knockback_resistance).clamp(0.0, 1.0);
                            let sp = (v.x * v.x + v.z * v.z).sqrt().max(1e-4);
                            let p = &mut players[j];
                            if hurt.full {
                                combat::knock_back(p, &[(c.base_knockback, v.x / sp, v.z / sp)]);
                            }
                            if let Some((_, vel)) = p.incoming_knockback.last_mut().filter(|_| punch > 0.0) {
                                vel.x += v.x / sp * punch * resist;
                                vel.z += v.z / sp * punch * resist;
                            }
                        }
                    }
                }
                let pr = &mut projectiles[idx];
                pr.hit.push(j);
                pr.piercing_left -= 1;
                if pr.piercing_left < 0 {
                    dead = true;
                }
            }
        }

        if dead {
            projectiles.swap_remove(idx);
        } else {
            idx += 1;
        }
    }
    blasts
}

/// An arrow carries an eighth of the long Slow Falling potion's 4 minutes.
const SLOW_FALLING_ARROW_TICKS: u32 = 600;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn shooter() -> Player {
        let mut p = Player::new(0);
        p.pos = Vec3::ZERO;
        p.yaw = 0.0; // faces +z
        p.pitch = 0.0;
        p.on_ground = true;
        p.arrows = 8;
        p
    }

    fn full_bow_shot() -> PendingShot {
        PendingShot {
            speed: cfg().combat.arrow_max_speed,
            base_damage: cfg().combat.arrow_damage_per_speed,
            piercing: 0,
            crossbow: false,
            flame: false,
            punch: 0,
        }
    }

    #[test]
    fn a_moving_shooter_lends_the_arrow_its_horizontal_velocity() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut s = shooter();
        s.vel = Vec3::new(0.5, 0.3, 0.0);
        let mut ps = Vec::new();
        spawn(&mut ps, &mut s, 0, full_bow_shot(), &mut rng);
        let v = ps[0].vel;
        // +z aim at speed 3.0; x picks up the full 0.5, y picks up nothing
        // (grounded), spread is small.
        assert!((v.x - 0.5).abs() < 0.1, "x inherits shooter motion: {}", v.x);
        assert!(v.y.abs() < 0.1, "grounded: no vertical inheritance: {}", v.y);
        assert!(v.z > 2.5);
    }

    #[test]
    fn spread_is_random_but_small() {
        let mut rng = StdRng::seed_from_u64(7);
        let s = shooter();
        let mut zs = Vec::new();
        for _ in 0..32 {
            let mut sh = s.clone();
            let mut ps = Vec::new();
            spawn(&mut ps, &mut sh, 0, full_bow_shot(), &mut rng);
            zs.push((ps[0].vel.x, ps[0].vel.y));
        }
        let spread_x = zs.iter().map(|&(x, _)| x.abs()).fold(0.0_f32, f32::max);
        assert!(spread_x > 0.0, "there is some spread");
        assert!(spread_x < 0.2, "but it is bounded: {spread_x}");
        assert!(zs.iter().any(|&(x, _)| x != zs[0].0), "not identical every shot");
    }

    #[test]
    fn a_thrown_splash_poison_poisons_and_chips_a_nearby_target() {
        let mut thrower = shooter();
        thrower.counts[Item::SplashPoison.index()] = 2;
        let mut target = Player::new(1);
        target.pos = Vec3::new(0.0, 0.0, 3.0); // straight ahead, inside the cloud
        let mut ps = Vec::new();
        throw_item(&mut ps, &mut thrower, 0, Item::SplashPoison);
        assert_eq!(thrower.counts[Item::SplashPoison.index()], 1, "one potion consumed");
        assert_eq!(ps.len(), 1);

        let mut players = [thrower, target];
        let terrain = Terrain::flat();
        let world = BlockWorld::default();
        let mut ev = [StepEvents::default(); 2];
        for _ in 0..30 {
            step_all(&mut ps, &mut players, &mut Vec::new(), &world, &terrain, &mut ev);
            if ps.is_empty() {
                break;
            }
        }
        assert!(ps.is_empty(), "the potion broke on impact");
        assert!(players[1].effects.has(Effect::Poison), "target is poisoned");
        // Let the poison tick a few times and confirm it costs HP but not the last point.
        players[1].hp = 3.0;
        let mut lost = 0.0;
        for _ in 0..200 {
            let (_, p) = players[1].effects.tick();
            if p > 0.0 && players[1].hp > 1.0 {
                let d = p.min(players[1].hp - 1.0);
                players[1].hp -= d;
                lost += d;
            }
        }
        assert!(lost > 0.0 && players[1].hp >= 1.0, "poison chipped {lost} HP, never lethal");
    }

    #[test]
    fn a_splash_speed_on_yourself_speeds_you_up() {
        let mut p = shooter();
        p.counts[Item::SplashSpeed.index()] = 1;
        p.pitch = 1.4; // look almost straight down so it lands at our feet
        let mut ps = Vec::new();
        throw_item(&mut ps, &mut p, 0, Item::SplashSpeed);
        let mut players = [p];
        let terrain = Terrain::flat();
        let world = BlockWorld::default();
        let mut ev = [StepEvents::default(); 1];
        for _ in 0..20 {
            step_all(&mut ps, &mut players, &mut Vec::new(), &world, &terrain, &mut ev);
            if ps.is_empty() {
                break;
            }
        }
        assert!(players[0].effects.has(Effect::Speed));
        assert!(players[0].effects.move_multiplier() > 1.0);
    }

    #[test]
    fn a_flame_arrow_ignites_and_punch_adds_knockback() {
        let fire_arrow = |flame: bool, punch: u32| -> (f32, f32) {
            let mut rng = StdRng::seed_from_u64(4);
            let mut atk = shooter();
            let mut tgt = Player::new(1);
            tgt.pos = Vec3::new(0.0, 0.0, 4.0);
            tgt.armor.points = 0.0;
            tgt.armor.protection_epf = 0.0;
            let mut players = [atk.clone(), tgt];
            let mut ps = Vec::new();
            let shot = PendingShot { flame, punch, ..full_bow_shot() };
            spawn(&mut ps, &mut atk, 0, shot, &mut rng);
            let terrain = Terrain::flat();
            let world = BlockWorld::default();
            let mut ev = [StepEvents::default(); 2];
            for _ in 0..40 {
                step_all(&mut ps, &mut players, &mut Vec::new(), &world, &terrain, &mut ev);
            }
            players[1].receive_knockback();
            (players[1].burn_time_left, players[1].vel.z.abs())
        };
        let (burn_plain, kb_plain) = fire_arrow(false, 0);
        let (burn_flame, _) = fire_arrow(true, 0);
        let (_, kb_punch) = fire_arrow(false, 2);
        assert_eq!(burn_plain, 0.0);
        assert!(burn_flame > 0.0, "flame arrow sets the target on fire");
        assert!(kb_punch > kb_plain, "Punch II hits harder: {kb_punch} vs {kb_plain}");
    }

    #[test]
    fn a_slower_arrow_hits_softer() {
        // Two arrows straight at a target, one full-draw one half; the
        // faster one must carry more impact damage.
        let hit_dmg = |speed: f32| -> f32 {
            let mut rng = StdRng::seed_from_u64(3);
            let mut atk = shooter();
            let mut tgt = Player::new(1);
            tgt.pos = Vec3::new(0.0, 0.0, 4.0);
            tgt.armor.points = 0.0;
            tgt.armor.protection_epf = 0.0;
            let mut players = [atk.clone(), tgt];
            let mut ps = Vec::new();
            let shot = PendingShot { speed, ..full_bow_shot() };
            spawn(&mut ps, &mut atk, 0, shot, &mut rng);
            let terrain = Terrain::flat();
            let world = BlockWorld::default();
            let mut ev = [StepEvents::default(); 2];
            for _ in 0..40 {
                step_all(&mut ps, &mut players, &mut Vec::new(), &world, &terrain, &mut ev);
            }
            ev[1].damage_taken
        };
        let fast = hit_dmg(3.0);
        let slow = hit_dmg(1.5);
        assert!(fast > slow && slow > 0.0, "fast {fast} vs slow {slow}");
    }
}
