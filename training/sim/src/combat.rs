//! Melee combat: vanilla's attack-charge damage scaling, its three hit
//! types (sweep, critical, sprint) and the knockback each imparts, the
//! 20-tick hurt-invulnerability window, 180-deg shield blocking, the sweep
//! attack's area of effect, and per-weapon stats (sword / axe / pickaxe,
//! Sharpness) including the axe's shield-disable.
//!
//! An attack has two halves, as over a real connection. `swing` is the client's:
//! an eye-ray target pick and the sprint-hit sprint-reset. `land` is the server's,
//! half a ping later: the damage / knockback math (`resolve_attack` +
//! `apply_*_knockback`), attack exhaustion, the sweep AoE and the mace's smash.
//! The spear is in `spear.rs`, bows/crossbows in `projectile.rs`.

pub const MAX_HP: f32 = 20.0;
/// Vanilla `isSweepAttack`: no sweep at or above 2.5x the walk speed attribute
/// of horizontal movement per tick.
const SWEEP_MAX_MOVE_PER_TICK: f32 = 2.5 * crate::physics::WALK_ACCEL_PER_TICK;

use crate::arena::StepEvents;
use crate::blocks::BlockWorld;
use crate::config::cfg;
use crate::crystal::Crystal;
use crate::explosion;
use crate::kit::{Gear, Item};
use crate::physics::{aabb_overlap, look_direction, Aabb, Vec3, EYE_HEIGHT, PLAYER_HEIGHT, PLAYER_RADIUS};
use crate::player::{add_exhaustion, half_trip_ticks, Player};
use crate::terrain::Terrain;

/// Which of vanilla's three melee hit types landed. `Sweep` is the default:
/// no special condition (charged while falling or sprinting) applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitType {
    Sweep,
    Critical,
    SprintKnockback,
}

/// The victim's armour profile (from their kit's `Loadout`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Armor {
    pub points: f32,
    pub toughness: f32,
    /// Protection: 1 point per level, against everything but starving.
    pub protection_epf: f32,
    /// Blast Protection: 2 more points per level, against explosions only.
    pub blast_epf: f32,
    /// Feather Falling: 3 more points per level, against falls and ender pearls.
    pub fall_epf: f32,
    /// Knockback Resistance attribute, 0..1: fraction of an incoming
    /// knockback impulse ignored (netherite, or a config's `enchants`).
    pub knockback_resistance: f32,
    /// The same for the push of explosions (Blast Protection, 0.15 per level).
    pub explosion_knockback_resistance: f32,
}

/// What hurts a player, which decides what of their armour helps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Damage {
    /// A hit, with the attacker's Breach level.
    Melee { breach: u32 },
    Projectile,
    Explosion,
    Lava,
    /// Being on fire.
    Burn,
    Fall,
    EnderPearl,
    Magic,
    /// Flying into a wall with an elytra.
    Wall,
    Starve,
}

impl Damage {
    pub fn is_fire(self) -> bool {
        matches!(self, Damage::Lava | Damage::Burn)
    }

    /// `damage` after armour points and the protection enchantments.
    pub fn after_armor(self, damage: f32, armor: &Armor) -> f32 {
        let after_points = match self {
            Damage::Melee { breach } => after_armor_points(damage, armor, 0.15 * breach as f32),
            Damage::Projectile | Damage::Explosion | Damage::Lava => after_armor_points(damage, armor, 0.0),
            _ => damage,
        };
        let epf = match self {
            Damage::Starve => return after_points,
            Damage::Explosion => armor.protection_epf + armor.blast_epf,
            Damage::Fall | Damage::EnderPearl => armor.protection_epf + armor.fall_epf,
            _ => armor.protection_epf,
        };
        after_points * (1.0 - epf.clamp(0.0, 20.0) / 25.0)
    }
}

/// Vanilla `CombatRules.getDamageAfterAbsorb`. `breach` is taken off the share that
/// the armour absorbs.
fn after_armor_points(damage: f32, armor: &Armor, breach: f32) -> f32 {
    let g = (armor.points - 4.0 * damage / (8.0 + armor.toughness)).clamp(armor.points * 0.2, 20.0);
    damage * (1.0 - (g / 25.0 - breach).clamp(0.0, 1.0))
}

/// The stats of the weapon a melee hit is resolved with. Damage and speed are
/// attributes, so under attribute swapping they are the *previously* held weapon's;
/// everything else belongs to the item now in hand (see `swing`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Weapon {
    pub base_damage: f32,
    pub sharpness_bonus: f32,
    pub recharge_seconds: f32,
    /// A hit with this weapon disables a blocking target's shield (axe).
    pub disables_shield: bool,
    /// A full-charge, near-stationary, grounded swing with this weapon
    /// triggers the sweep AoE. Vanilla: swords only.
    pub sweeps: bool,
    /// Share of the hit that Sweeping Edge adds to a sweep.
    pub sweep_ratio: f32,
    pub knockback: u32,
    pub fire_aspect: u32,
    pub is_mace: bool,
    pub density: u32,
    pub wind_burst: u32,
    pub breach: u32,
}

pub struct AttackResult {
    /// Damage after the shield but before the hurt timer and armour, which
    /// `Player::hurt` applies in vanilla's order.
    pub damage: f32,
    /// The part of it a sweep's Sweeping Edge scales with (no enchantment damage).
    pub base_damage: f32,
    pub hit_type: HitType,
    /// The target's raised shield caught this hit (from within the frontal
    /// arc): damage reduced, no knockback.
    pub blocked: bool,
    /// This hit should disable the target's shield for
    /// `combat.axe_shield_disable_seconds` (an axe hit, or an
    /// attribute-swapped hit carrying the axe trait, landing on a shield).
    pub disable_shield: bool,
    /// This swing is a vanilla sweep attack: also deal `combat.sweep_damage`
    /// + knockback to every *other* player in the sweep box.
    pub triggers_sweep: bool,
}

/// The subset of attacker state needed to resolve a melee attack.
#[derive(Clone)]
pub struct AttackerState {
    pub pos: Vec3,
    /// Has dropped since it left the ground (vanilla `fallDistance > 0`).
    pub falling: bool,
    pub on_ground: bool,
    pub sprinting: bool,
    /// In water - vanilla can't land a critical hit while submerged.
    pub in_water: bool,
    /// Horizontal distance moved *last* tick (vanilla `walkDist` delta) - a
    /// sweep only triggers when moving no faster than a walk.
    pub dist_moved_last_tick: f32,
    /// Seconds since this attacker last swung.
    pub time_since_last_attack: f32,
    /// Flat melee-damage delta from Strength / Weakness (see `effects`),
    /// added to the weapon base before the attack-charge multiplier.
    pub effect_damage_add: f32,
    pub fall_distance: f32,
    pub gliding: bool,
}

/// The subset of target state needed to resolve a melee attack.
pub struct TargetState {
    pub pos: Vec3,
    pub yaw: f32,
    /// Shield raised far enough to block *and* not currently axe-disabled.
    pub shield_up: bool,
}

/// Vanilla's "attack strength scale" for a weapon with the given recharge
/// time: 0 right after swinging, ramping to 1.0 once recharged.
pub fn strength_scale(time_since_last_attack: f32, recharge_seconds: f32) -> f32 {
    ((time_since_last_attack + 0.5 * crate::physics::DT) / recharge_seconds.max(1e-3)).clamp(0.0, 1.0)
}

/// Vanilla's damage multiplier from attack strength: 20% floor right after
/// swinging, ramping to 100% at full charge.
pub fn damage_multiplier(strength_scale: f32) -> f32 {
    0.2 + strength_scale * strength_scale * 0.8
}

/// Dot-product threshold for a shield to catch a hit, from the configured
/// arc (degrees, total). 180 deg -> 0.0 (front hemisphere).
fn shield_block_dot() -> f32 {
    (cfg().combat.shield_block_arc_degrees.to_radians() * 0.5).cos()
}

/// Is a hit from `attacker_pos` caught by `target`'s raised shield?
pub fn shield_blocks(target: &TargetState, attacker_pos: Vec3) -> bool {
    if !target.shield_up {
        return false;
    }
    let to_attacker = Vec3::new(attacker_pos.x - target.pos.x, 0.0, attacker_pos.z - target.pos.z);
    let len = (to_attacker.x * to_attacker.x + to_attacker.z * to_attacker.z).sqrt();
    if len < 1e-4 {
        return true;
    }
    let look = look_direction(target.yaw, 0.0);
    let dot = (look.x * to_attacker.x + look.z * to_attacker.z) / len;
    dot > shield_block_dot()
}

/// Applies vanilla's hurt-invulnerability / last-damage rule. Returns
/// `(damage_to_apply, new_last_damage, refresh_timer)`.
///
/// Vanilla `LivingEntity.hurt`: the invulnerability timer is 20 ticks
/// (`hurt_invulnerability_seconds`). While it is in its *first half*
/// (`invulnerableTime > 10`) a further hit only lands if it exceeds the hit
/// that opened the window, only the difference is dealt, and the timer is
/// **not** refreshed. Once past the halfway point the next hit lands in full
/// and resets the timer. `refresh_timer` reports which branch was taken.
pub fn apply_iframes(
    incoming: f32,
    invuln_time_left: f32,
    last_damage: f32,
) -> (f32, f32, bool) {
    let window = cfg().combat.hurt_invulnerability_seconds;
    if invuln_time_left > 0.5 * window {
        if incoming > last_damage {
            (incoming - last_damage, incoming, false)
        } else {
            (0.0, last_damage, false)
        }
    } else {
        (incoming, incoming, true)
    }
}

/// Moving away faster than this (blocks per tick) counts as backing off.
const BACKING_OFF_SPEED: f32 = 0.05;

/// Vanilla `Player.attack`: both special hits need a nearly-full swing, so
/// a spam-clicked sprint hit is a plain weak hit with no extra knockback.
/// A crit also needs to be falling, out of water and not sprinting.
fn hit_type(attacker: &AttackerState, weapon: &Weapon) -> HitType {
    let strength = strength_scale(attacker.time_since_last_attack, weapon.recharge_seconds);
    if strength <= cfg().combat.charged_hit_threshold {
        HitType::Sweep
    } else if attacker.sprinting {
        HitType::SprintKnockback
    } else if attacker.falling && !attacker.on_ground && !attacker.in_water {
        HitType::Critical
    } else {
        HitType::Sweep
    }
}

/// Resolves a melee hit that raycasting has already confirmed connects.
pub fn resolve_attack(
    attacker: &AttackerState,
    weapon: &Weapon,
    target: &TargetState,
) -> AttackResult {
    let combat = &cfg().combat;

    let strength = strength_scale(attacker.time_since_last_attack, weapon.recharge_seconds);
    let mut damage =
        (weapon.base_damage + attacker.effect_damage_add).max(0.0) * damage_multiplier(strength);
    let charged = strength > combat.charged_hit_threshold;
    let hit_type = hit_type(attacker, weapon);
    if weapon.is_mace && attacker.can_smash() {
        damage += smash_damage(attacker.fall_distance, weapon.density);
    }
    if hit_type == HitType::Critical {
        damage *= combat.crit_damage_multiplier;
    }
    let base_damage = damage;
    // Enchantment damage scales linearly with charge and is not crit-boosted.
    damage += weapon.sharpness_bonus * strength;

    let triggers_sweep = hit_type == HitType::Sweep
        && weapon.sweeps
        && attacker.on_ground
        && charged
        && attacker.dist_moved_last_tick < SWEEP_MAX_MOVE_PER_TICK;

    let blocked = shield_blocks(target, attacker.pos);
    // An axe hit (or attribute-swapped axe trait) that lands on a *raised*
    // shield disables it - whether or not the block itself succeeds.
    let disable_shield = weapon.disables_shield && target.shield_up;
    if blocked {
        damage *= 1.0 - combat.shield_damage_block;
    }

    AttackResult { damage, base_damage, hit_type, blocked, disable_shield, triggers_sweep }
}

impl AttackerState {
    /// Vanilla `MaceItem.canSmashAttack`.
    fn can_smash(&self) -> bool {
        self.fall_distance > SMASH_MIN_FALL && !self.gliding
    }
}

/// How far to fall for a mace to smash, and for the shove around it to double.
const SMASH_MIN_FALL: f32 = 1.5;
const HEAVY_SMASH_FALL: f32 = 5.0;
/// Reach and strength of that shove.
const SMASH_SHOVE_RADIUS: f32 = 3.5;
const SMASH_SHOVE_POWER: f32 = 0.7;

/// What a mace adds after falling `fall` blocks: 4 a block for the first 3, 2 for the
/// next 5, 1 after that, and 0.5 a block per Density level.
fn smash_damage(fall: f32, density: u32) -> f32 {
    let bonus = if fall <= 3.0 {
        4.0 * fall
    } else if fall <= 8.0 {
        12.0 + 2.0 * (fall - 3.0)
    } else {
        22.0 + fall - 8.0
    };
    bonus + 0.5 * density as f32 * fall
}

/// Weapon stats for a melee hit. `base_item` is whose attributes the game resolves the
/// hit with (the previously held item under attribute swapping); `held` is what is in
/// hand now: its enchantments, and whether it sweeps, smashes or disables shields.
pub(crate) fn weapon_for(base_item: Item, held: Item, gear: &Gear) -> Weapon {
    let c = &cfg().combat;
    let tier = if gear.netherite { 1.0 } else { 0.0 };
    let (base, recharge) = match base_item {
        Item::Sword | Item::KnockbackSword => (c.sword_base_damage + tier, c.attack_recharge_seconds),
        Item::Axe => (c.axe_base_damage + tier, c.axe_attack_recharge_seconds),
        Item::Pickaxe => (c.pickaxe_base_damage + tier, 1.0 / 1.2),
        Item::Mace | Item::BreachMace => (6.0, 1.0 / 0.6),
        Item::Spear => (4.0 + tier, crate::spear::stats(gear).recharge_seconds),
        // fist / bow / anything else
        _ => (1.0, 0.25),
    };
    let sharpness = match held {
        Item::Sword | Item::KnockbackSword => gear.sharpness,
        Item::Axe => gear.axe_sharpness,
        Item::Spear => gear.spear_sharpness,
        _ => 0,
    };
    let weapon = Weapon {
        base_damage: base,
        sharpness_bonus: if sharpness > 0 { c.sharpness_per_level * sharpness as f32 + 0.5 } else { 0.0 },
        recharge_seconds: recharge,
        disables_shield: held == Item::Axe,
        ..Weapon::default()
    };
    match held {
        Item::Sword | Item::KnockbackSword => Weapon {
            sweeps: true,
            sweep_ratio: if gear.sweeping > 0 { gear.sweeping as f32 / (gear.sweeping + 1) as f32 } else { 0.0 },
            knockback: gear.knockback.max((held == Item::KnockbackSword) as u32),
            fire_aspect: gear.fire_aspect,
            ..weapon
        },
        Item::Mace => Weapon { is_mace: true, density: gear.density, wind_burst: gear.wind_burst, ..weapon },
        Item::BreachMace => Weapon { is_mace: true, breach: gear.breach, ..weapon },
        _ => weapon,
    }
}

/// Who or what a swing goes for.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Target {
    Player(usize),
    Crystal(u32),
    /// Everything along the spear, which the server finds out itself.
    Stab,
}

/// A melee attack on its way to the server, with everything the server knows
/// about the attacker when it arrives (their packets arrive in order).
#[derive(Clone)]
pub(crate) struct Swing {
    pub ticks_left: u32,
    pub attacker: usize,
    pub target: Target,
    pub eye: Vec3,
    pub look: Vec3,
    pub forward: Vec3,
    pub state: AttackerState,
    pub weapon: Weapon,
}

/// Player `i` clicks: the client's half of a melee attack. Like both live
/// clients, it only clicks with an enemy under the crosshair: holding attack at
/// thin air keeps the weapon charged. The client picks the target, resets the
/// charge, and ends its own sprint after a sprint hit, all before the server knows.
#[allow(clippy::needless_range_loop)]
pub(crate) fn swing(
    i: usize,
    players: &mut [Player],
    crystals: &[Crystal],
    world: &BlockWorld,
    terrain: &Terrain,
    ev: &mut [StepEvents],
) -> Option<Swing> {
    let combat_cfg = &cfg().combat;
    let atk = &players[i];
    let eye = Vec3::new(atk.pos.x, atk.pos.y + EYE_HEIGHT, atk.pos.z);
    let look = look_direction(atk.yaw, atk.pitch);
    // The attacker raycasts against its own (latency-stale) view of everyone
    // else, so a laggy swing lands where the target *was*.
    let mut picked: Option<(Target, f32)> = None;
    for j in 0..players.len() {
        if j == i || !players[j].alive() {
            continue;
        }
        let hitbox = players[j].delayed_hitbox(atk.delay_ms).inflate(combat_cfg.hitbox_expansion);
        if let Some(t) = hitbox.ray_intersect(eye, look) {
            if t <= combat_cfg.attack_reach
                && picked.is_none_or(|(_, bt)| t < bt)
                && !world.ray_blocked(eye, look, t, terrain)
            {
                picked = Some((Target::Player(j), t));
            }
        }
    }
    for c in crystals.iter().filter(|c| c.seen_by(atk)) {
        if let Some(t) = c.hitbox().ray_intersect(eye, look) {
            if t <= combat_cfg.attack_reach
                && picked.is_none_or(|(_, bt)| t < bt)
                && !world.ray_blocked(eye, look, t, terrain)
            {
                picked = Some((Target::Crystal(c.id), t));
            }
        }
    }

    // Attribute swap (MC-28289): a same-tick slot switch makes the hit
    // resolve with the *previously* held item's damage and speed.
    let swapped = cfg().attribute_swapping && atk.held_changed_this_step;
    let base_item = if swapped { atk.prev_held } else { atk.held };
    let weapon = weapon_for(base_item, atk.held, &atk.gear);
    if atk.held == Item::Spear {
        // A stab needs a full charge, and works on thin air (for its lunge).
        if atk.time_since_last_attack < weapon.recharge_seconds - 1e-4 {
            return None;
        }
        picked = Some((Target::Stab, 0.0));
    }
    let Some((target, _)) = picked else {
        ev[i].swing_waste = 1.0;
        return None;
    };
    let state = AttackerState {
        pos: atk.pos,
        falling: atk.fall_distance > 0.0,
        on_ground: atk.on_ground,
        sprinting: atk.sprint_hit_ready(),
        in_water: world.player_contact(atk.pos).water,
        dist_moved_last_tick: atk.dist_moved_last_tick,
        time_since_last_attack: atk.time_since_last_attack,
        effect_damage_add: atk.effects.attack_damage_add(),
        fall_distance: atk.fall_distance,
        gliding: atk.gliding,
    };
    let hit_type = hit_type(&state, &weapon);
    if let Target::Player(j) = target {
        let strength = strength_scale(state.time_since_last_attack, weapon.recharge_seconds);
        ev[i].swept = hit_type == HitType::Sweep && !(weapon.is_mace && state.can_smash());
        ev[i].weak = strength <= cfg().combat.charged_hit_threshold;
        ev[i].sprint_sweep = !ev[i].weak && atk.sprinting && atk.sprint_spent;
        let (dx, dz) = (players[j].pos.x - state.pos.x, players[j].pos.z - state.pos.z);
        let away = (players[j].vel.x * dx + players[j].vel.z * dz) / dx.hypot(dz).max(1e-3);
        ev[i].chase_sweep = ev[i].sprint_sweep && away > BACKING_OFF_SPEED;
        ev[i].swing_waste = 1.0 - strength;
    }

    let swing = Swing {
        ticks_left: half_trip_ticks(atk.delay_ms),
        attacker: i,
        target,
        eye,
        look,
        forward: atk.forward(),
        state,
        weapon,
    };
    let atk = &mut players[i];
    atk.time_since_last_attack = 0.0;
    let knocks = hit_type == HitType::SprintKnockback || weapon.knockback > 0;
    if knocks && matches!(target, Target::Player(_)) {
        atk.vel.x *= 0.6;
        atk.vel.z *= 0.6;
        atk.sprinting = false;
        atk.sprint_spent = true;
    }
    Some(swing)
}

/// The server's half of a hit on a player: `s` arrives, is checked against where the
/// target is *now* (vanilla `handleInteract`) and does its damage, knockback and sweep.
/// The knockback still has to travel to the victim's client.
#[allow(clippy::needless_range_loop)]
pub(crate) fn land(
    s: Swing,
    tj: usize,
    players: &mut [Player],
    world: &BlockWorld,
    terrain: &Terrain,
    ev: &mut [StepEvents],
) {
    let combat_cfg = &cfg().combat;
    let i = s.attacker;
    if !players[i].alive() || !players[tj].alive() {
        return;
    }
    let live_box = Aabb::player_box(players[tj].pos, players[tj].hitbox_height());
    if live_box.distance_to_point(s.eye) > combat_cfg.server_interact_range {
        return;
    }
    let same_team = players[i].team == players[tj].team;
    let friendly_fire = cfg().friendly_fire;
    let result = resolve_attack(&s.state, &s.weapon, &players[tj].target_state());

    // Any landed hit costs 0.1 exhaustion.
    add_exhaustion(&mut players[i], combat_cfg.attack_exhaustion);

    if same_team && !friendly_fire {
        return;
    }

    if result.disable_shield {
        let tp = &mut players[tj];
        tp.shield_disabled_time = cfg().combat.axe_shield_disable_seconds;
        tp.shield_time = 0.0;
    }

    let hurt = hurt_by(i, tj, result.damage, Damage::Melee { breach: s.weapon.breach }, players, ev);
    if hurt.landed && !result.blocked {
        // Fire Aspect (sword): a landed hit ignites the target.
        if s.weapon.fire_aspect > 0 {
            let secs = s.weapon.fire_aspect as f32 * combat_cfg.fire_aspect_seconds_per_level;
            players[tj].burn_time_left = players[tj].burn_time_left.max(secs);
        }
        apply_knockback(s.state.pos, s.forward, s.weapon.knockback, &mut players[tj], result.hit_type, hurt.full);
        if hurt.full {
            ev[i].full_hit_on = Some(tj);
            ev[i].charged_hit = strength_scale(s.state.time_since_last_attack, s.weapon.recharge_seconds)
                > combat_cfg.charged_hit_threshold;
            ev[i].crit = result.hit_type == HitType::Critical;
            ev[i].sprint_hit = result.hit_type == HitType::SprintKnockback;
        }
        if s.weapon.is_mace && s.state.can_smash() {
            smash(&s, tj, players, world, terrain, ev);
        }
    }

    if result.triggers_sweep {
        sweep(&s, tj, &result, players, ev);
    }
}

/// `raw` damage from player `i` to player `j`, booked in both players' events.
pub(crate) fn hurt_by(
    i: usize,
    j: usize,
    raw: f32,
    kind: Damage,
    players: &mut [Player],
    ev: &mut [StepEvents],
) -> crate::player::Hurt {
    let hurt = players[j].hurt(raw, kind);
    ev[j].damage_taken += hurt.lost;
    if i != j {
        if players[i].team == players[j].team {
            ev[i].friendly_damage += hurt.lost;
        } else {
            ev[i].damage_dealt += hurt.lost;
        }
    }
    hurt
}

/// A mace hit out of a fall: it stops the fall, shoves whoever stands around the target,
/// and with Wind Burst throws the attacker back up.
fn smash(s: &Swing, tj: usize, players: &mut [Player], world: &BlockWorld, terrain: &Terrain, ev: &mut [StepEvents]) {
    let i = s.attacker;
    let center = players[tj].pos;
    let heavy = if s.state.fall_distance > HEAVY_SMASH_FALL { 2.0 } else { 1.0 };
    for (k, p) in players.iter_mut().enumerate() {
        let d = Vec3::new(p.pos.x - center.x, p.pos.y - center.y, p.pos.z - center.z);
        let dist = d.length();
        if k == i || k == tj || !p.alive() || dist > SMASH_SHOVE_RADIUS || dist < 1e-4 {
            continue;
        }
        let power = (SMASH_SHOVE_RADIUS - dist) * SMASH_SHOVE_POWER * heavy * (1.0 - p.armor.knockback_resistance);
        if power > 0.0 {
            p.shove(Vec3::new(d.x / dist * power, 0.7, d.z / dist * power));
        }
    }

    let atk = &mut players[i];
    let ticks = half_trip_ticks(atk.delay_ms);
    atk.incoming_knockback.push((ticks, Vec3::new(0.0, 0.01, 0.0)));
    atk.ignore_fall_from(s.state.pos.y);
    atk.forget_fall(s.state.fall_distance);
    if s.weapon.wind_burst > 0 {
        let multiplier = [1.2, 1.75, 2.2][s.weapon.wind_burst.min(3) as usize - 1];
        let blast = explosion::Blast::wind(s.state.pos, 3.5, multiplier, i);
        explosion::hit_players(&blast, players, world, terrain, ev);
    }
}

/// The hit on everybody else around the target of a sweep.
#[allow(clippy::needless_range_loop)]
fn sweep(s: &Swing, tj: usize, result: &AttackResult, players: &mut [Player], ev: &mut [StepEvents]) {
    let i = s.attacker;
    let tp = players[tj].pos;
    let sr = cfg().combat.sweep_range;
    let sweep_box = Aabb {
        min: Vec3::new(tp.x - PLAYER_RADIUS - sr, tp.y - 0.25, tp.z - PLAYER_RADIUS - sr),
        max: Vec3::new(tp.x + PLAYER_RADIUS + sr, tp.y + PLAYER_HEIGHT + 0.25, tp.z + PLAYER_RADIUS + sr),
    };
    let strength = strength_scale(s.state.time_since_last_attack, s.weapon.recharge_seconds);
    let base = cfg().combat.sweep_damage + s.weapon.sweep_ratio * result.base_damage;
    for k in 0..players.len() {
        if k == i || k == tj || !players[k].alive() {
            continue;
        }
        if players[k].team == players[i].team && !cfg().friendly_fire {
            continue;
        }
        if !aabb_overlap(&Aabb::player_at(players[k].pos), &sweep_box) {
            continue;
        }
        let raw = (base + s.weapon.sharpness_bonus) * strength;
        if hurt_by(i, k, raw, Damage::Melee { breach: 0 }, players, ev).landed {
            apply_sweep_knockback(s.state.pos, &mut players[k]);
        }
    }
}

/// Vanilla `LivingEntity.knockback`: halve `vel`, then push it by `strength`
/// along the unit direction `(dir_x, dir_z)`, plus a capped hop while the target
/// is grounded.
fn push(target: &Player, vel: &mut Vec3, strength: f32, dir_x: f32, dir_z: f32) {
    let s = strength * (1.0 - target.armor.knockback_resistance).clamp(0.0, 1.0);
    if s <= 0.0 {
        return;
    }
    vel.x = vel.x / 2.0 + dir_x * s;
    vel.z = vel.z / 2.0 + dir_z * s;
    if target.on_ground {
        vel.y = (vel.y / 2.0 + s).min(cfg().combat.knockback_vertical_cap);
    }
}

/// Knock `target` back with vanilla's pushes, each `(strength, dir_x, dir_z)`.
/// The server doesn't know how fast a player runs, so the result replaces their
/// speed when it reaches their client.
pub(crate) fn knock_back(target: &mut Player, pushes: &[(f32, f32, f32)]) {
    if target.armor.knockback_resistance >= 1.0 || pushes.is_empty() {
        return;
    }
    let mut vel = Vec3::new(0.0, target.vel.y, 0.0);
    for &(strength, x, z) in pushes {
        push(target, &mut vel, strength, x, z);
    }
    let ticks = half_trip_ticks(target.delay_ms);
    target.incoming_knockback.push((ticks, vel));
}

/// A melee hit's knockback, as vanilla's two separate pushes: the base one
/// away from the attacker (only for a hit that opened a new hurt window), then
/// the sprint / Knockback-enchant one along the attacker's *facing*.
fn apply_knockback(from: Vec3, forward: Vec3, enchant: u32, target: &mut Player, hit_type: HitType, full_hit: bool) {
    let c = &cfg().combat;
    let mut pushes = Vec::with_capacity(2);
    if full_hit {
        pushes.extend(away_from(from, target).map(|(x, z)| (c.base_knockback, x, z)));
    }
    let mut extra = enchant as f32 * c.knockback_enchant_per_level;
    if hit_type == HitType::SprintKnockback {
        extra += c.sprint_knockback_bonus;
    }
    if extra > 0.0 {
        pushes.push((extra, forward.x, forward.z));
    }
    knock_back(target, &pushes);
}

fn apply_sweep_knockback(from: Vec3, target: &mut Player) {
    if let Some((x, z)) = away_from(from, target) {
        knock_back(target, &[(cfg().combat.sweep_knockback, x, z)]);
    }
}

/// Unit direction on the ground from `from` to `target`.
fn away_from(from: Vec3, target: &Player) -> Option<(f32, f32)> {
    let (dx, dz) = (target.pos.x - from.x, target.pos.z - from.z);
    let dist = dx.hypot(dz);
    (dist > 1e-4).then(|| (dx / dist, dz / dist))
}

/// Both halves of an attack at once, for tests of the hit itself.
#[cfg(test)]
pub(crate) fn resolve_melee(
    i: usize,
    players: &mut [Player],
    world: &BlockWorld,
    terrain: &Terrain,
    ev: &mut [StepEvents],
) {
    if let Some(s) = swing(i, players, &[], world, terrain, ev) {
        let Target::Player(target) = s.target else { return };
        land(s, target, players, world, terrain, ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diamond() -> Armor {
        Armor { points: 20.0, toughness: 8.0, ..Armor::default() }
    }

    fn atk() -> AttackerState {
        AttackerState {
            pos: Vec3::ZERO,
            falling: false,
            on_ground: true,
            sprinting: false,
            in_water: false,
            dist_moved_last_tick: 0.0,
            time_since_last_attack: crate::player::FULLY_CHARGED,
            effect_damage_add: 0.0,
            fall_distance: 0.0,
            gliding: false,
        }
    }

    fn tgt() -> TargetState {
        TargetState {
            pos: Vec3::new(0.0, 0.0, 2.0),
            yaw: 0.0,
            shield_up: false,
        }
    }

    #[test]
    fn armor_reduction_is_deterministic_and_drops_the_pre_1_9_roll() {
        // Full diamond, no Protection: two identical calls must agree exactly
        // (the old formula rolled `nextFloat()*0.5+0.5` and would not).
        let a = Damage::Projectile.after_armor(10.0, &diamond());
        let b = Damage::Projectile.after_armor(10.0, &diamond());
        assert_eq!(a, b);
        assert!(a < 10.0 && a > 0.0);
    }

    #[test]
    fn epf_only_bypasses_armor_points() {
        let armored = Armor { protection_epf: 10.0, ..diamond() };
        // 10 EPF -> 1 - 10/25 = 0.6
        assert!((Damage::Magic.after_armor(5.0, &armored) - 3.0).abs() < 1e-4);
        // and armor points do nothing here
        assert_eq!(Damage::Magic.after_armor(5.0, &diamond()), 5.0);
    }

    #[test]
    fn iframes_partial_rule_only_applies_in_the_first_half_and_does_not_refresh() {
        let w = cfg().combat.hurt_invulnerability_seconds;
        // Fresh window, a bigger follow-up: only the difference lands, timer
        // is NOT refreshed.
        let (dmg, last, refresh) = apply_iframes(8.0, w, 5.0);
        assert_eq!((dmg, last, refresh), (3.0, 8.0, false));
        // A weaker follow-up in the first half: nothing.
        assert_eq!(apply_iframes(4.0, 0.9 * w, 5.0), (0.0, 5.0, false));
        // Past the halfway mark: a hit lands in full and refreshes.
        let (dmg, last, refresh) = apply_iframes(4.0, 0.4 * w, 5.0);
        assert_eq!((dmg, last, refresh), (4.0, 4.0, true));
    }

    #[test]
    fn only_a_sword_triggers_the_sweep_aoe() {
        let sword = weapon_for(Item::Sword, Item::Sword, &Gear::default());
        let axe = weapon_for(Item::Axe, Item::Axe, &Gear::default());
        let fist = weapon_for(Item::Empty, Item::Empty, &Gear::default());
        assert!(resolve_attack(&atk(), &sword, &tgt()).triggers_sweep);
        assert!(!resolve_attack(&atk(), &axe, &tgt()).triggers_sweep);
        assert!(!resolve_attack(&atk(), &fist, &tgt()).triggers_sweep);
    }

    fn knockback_pair(atk_knockback: u32, target_resist: f32) -> (Player, Player) {
        let mut a = Player::new(0);
        a.pos = Vec3::new(0.0, 0.0, 0.0);
        a.gear.knockback = atk_knockback;
        let mut t = Player::new(1);
        t.pos = Vec3::new(0.0, 0.0, 2.0); // 2 blocks in +z from the attacker
        t.vel = Vec3::ZERO;
        t.on_ground = false; // isolate the horizontal push
        t.armor.knockback_resistance = target_resist;
        (a, t)
    }

    /// `a` hits `t`, and the knockback reaches `t` right away.
    fn knock(a: &Player, t: &mut Player, hit_type: HitType, full_hit: bool) {
        apply_knockback(a.pos, a.forward(), a.gear.knockback, t, hit_type, full_hit);
        t.receive_knockback();
    }

    #[test]
    fn knockback_enchant_adds_push_and_resistance_removes_it() {
        let plain = {
            let (a, mut t) = knockback_pair(0, 0.0);
            knock(&a, &mut t, HitType::Sweep, true);
            t.vel.z.abs()
        };
        let enchanted = {
            let (a, mut t) = knockback_pair(2, 0.0);
            knock(&a, &mut t, HitType::Sweep, true);
            t.vel.z.abs()
        };
        let resisted = {
            let (a, mut t) = knockback_pair(2, 1.0); // full resistance
            knock(&a, &mut t, HitType::Sweep, true);
            t.vel.z.abs()
        };
        assert!(enchanted > plain, "Knockback II pushes harder: {enchanted} vs {plain}");
        assert!(resisted < 1e-6, "full Knockback Resistance cancels the push: {resisted}");
    }

    #[test]
    fn a_sprint_hit_needs_a_charged_swing() {
        let sword = weapon_for(Item::Sword, Item::Sword, &Gear::default());
        let hit = |charge_seconds: f32| {
            let a = AttackerState { sprinting: true, time_since_last_attack: charge_seconds, ..atk() };
            resolve_attack(&a, &sword, &tgt()).hit_type
        };
        assert_eq!(hit(crate::player::FULLY_CHARGED), HitType::SprintKnockback);
        assert_eq!(hit(0.1), HitType::Sweep, "a spam-clicked sprint hit is a plain weak hit");
    }

    #[test]
    fn sharpness_scales_with_charge_and_ignores_the_crit_multiplier() {
        let damage = |a: &AttackerState, sharp| {
            resolve_attack(a, &weapon_for(Item::Sword, Item::Sword, &Gear { sharpness: sharp, ..Gear::default() }), &tgt()).damage
        };
        let bonus = |a: &AttackerState| damage(a, 3) - damage(a, 0);
        let falling = AttackerState { on_ground: false, falling: true, ..atk() };
        assert!((damage(&falling, 0) - 7.0 * 1.5).abs() < 1e-4, "it is a crit");
        assert!((bonus(&atk()) - 2.0).abs() < 1e-4);
        assert!((bonus(&falling) - 2.0).abs() < 1e-4);
        // Half charge -> half the bonus.
        let half = AttackerState { time_since_last_attack: 0.625 * 0.5 - 0.025, ..atk() };
        assert!((bonus(&half) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn sprint_knockback_is_a_second_push_with_a_capped_hop() {
        let (a, mut t) = knockback_pair(0, 0.0); // attacker faces +z, at the target
        t.on_ground = true;
        knock(&a, &mut t, HitType::SprintKnockback, true);
        assert!((t.vel.z - (0.4 / 2.0 + 0.5)).abs() < 1e-5, "{}", t.vel.z);
        assert!((t.vel.y - 0.4).abs() < 1e-5, "hop is capped: {}", t.vel.y);
        assert!(t.on_ground, "grounded until it moves");
    }

    #[test]
    fn a_hit_inside_the_hurt_window_has_no_base_knockback() {
        let (a, mut t) = knockback_pair(0, 0.0);
        knock(&a, &mut t, HitType::Sweep, false);
        assert_eq!(t.vel, Vec3::ZERO);
    }

    #[test]
    fn fire_aspect_ignites_a_melee_target() {
        // Drive a real swing: attacker with Fire Aspect 1, target in reach.
        let mut players = [Player::new(0), Player::new(1)];
        players[0].pos = Vec3::new(0.0, 0.0, 0.0);
        players[0].held = Item::Sword;
        players[0].gear.fire_aspect = 1;
        players[0].time_since_last_attack = crate::player::FULLY_CHARGED;
        players[1].pos = Vec3::new(0.0, 0.0, 2.0);
        players[1].armor = diamond();
        let world = BlockWorld::default();
        let terrain = Terrain::flat();
        let mut ev = [StepEvents::default(); 2];
        resolve_melee(0, &mut players, &world, &terrain, &mut ev);
        assert!(ev[0].damage_dealt > 0.0, "the hit landed");
        assert!(
            players[1].burn_time_left >= cfg().combat.fire_aspect_seconds_per_level - 1e-3,
            "target is on fire for a Fire Aspect duration: {}",
            players[1].burn_time_left
        );
    }
}
