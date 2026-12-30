//! The spear's two attacks. A left click stabs everything along the look, once the
//! weapon is fully charged, and its Lunge throws the player forward. Holding use levels
//! the spear: whoever it touches takes damage from how fast the two approach each other.

use crate::arena::StepEvents;
use crate::blocks::BlockWorld;
use crate::combat::{self, Damage, Swing};
use crate::kit::{Gear, Item};
use crate::physics::{look_direction, Aabb, Vec3, EYE_HEIGHT};
use crate::player::{add_exhaustion, Player};
use crate::terrain::Terrain;

const MIN_REACH: f32 = 2.0;
const MAX_REACH: f32 = 4.5;
const HITBOX_MARGIN: f32 = 0.125;
const KNOCKBACK: f32 = 0.4;
/// A levelled spear needs this closing speed (blocks/s) to hurt, and this own speed to
/// knock back.
const MIN_CLOSING_SPEED: f32 = 4.6;
const MIN_KNOCKBACK_SPEED: f32 = 5.1;
/// Ticks before the levelled spear can touch the same player again.
const CONTACT_COOLDOWN: u32 = 10;

pub(crate) struct Stats {
    pub recharge_seconds: f32,
    damage_multiplier: f32,
    /// Ticks until the levelled spear hits, and how long after that it knocks back and hurts.
    delay: u32,
    knockback_ticks: u32,
    damage_ticks: u32,
}

pub(crate) fn stats(gear: &Gear) -> Stats {
    if gear.netherite {
        Stats { recharge_seconds: 1.15, damage_multiplier: 1.2, delay: 8, knockback_ticks: 110, damage_ticks: 175 }
    } else {
        Stats { recharge_seconds: 1.05, damage_multiplier: 1.075, delay: 10, knockback_ticks: 130, damage_ticks: 200 }
    }
}

/// How far `p`'s levelled spear is from hitting, 0..1.
pub(crate) fn charge_fraction(p: &Player) -> f32 {
    (p.spear_ticks as f32 / stats(&p.gear).delay as f32).min(1.0)
}

/// Everyone the spear of player `i` touches, looking along `look` from `eye`.
fn touched(i: usize, eye: Vec3, look: Vec3, players: &[Player], world: &BlockWorld, terrain: &Terrain) -> Vec<usize> {
    let v = players[i].move_speed();
    let reach = MAX_REACH + (v.x * look.x + v.y * look.y + v.z * look.z).max(0.0);
    let from = Vec3::new(eye.x + look.x * MIN_REACH, eye.y + look.y * MIN_REACH, eye.z + look.z * MIN_REACH);
    (0..players.len())
        .filter(|&j| {
            let p = &players[j];
            let hitbox = Aabb::player_box(p.pos, p.hitbox_height()).inflate(HITBOX_MARGIN);
            j != i
                && p.alive()
                && hitbox.ray_intersect(from, look).is_some_and(|t| {
                    t <= reach - MIN_REACH && !world.ray_blocked(eye, look, MIN_REACH + t, terrain)
                })
        })
        .collect()
}

/// The server's half of a stab.
pub(crate) fn land_stab(s: &Swing, players: &mut [Player], world: &BlockWorld, terrain: &Terrain, ev: &mut [StepEvents]) {
    let i = s.attacker;
    if !players[i].alive() {
        return;
    }
    let raw = s.weapon.base_damage + s.state.effect_damage_add + s.weapon.sharpness_bonus;
    for j in touched(i, s.eye, s.look, players, world, terrain) {
        stab(i, j, raw.max(0.0), s.forward, true, players, ev);
    }

    let atk = &mut players[i];
    let lunge = atk.gear.lunge as f32;
    if lunge > 0.0 && atk.food >= 7.0 && !s.state.in_water && !s.state.gliding {
        add_exhaustion(atk, 4.0 * lunge);
        atk.shove(Vec3::new(s.look.x * 0.458 * lunge, 0.0, s.look.z * 0.458 * lunge));
    }
}

/// One touch of player `j`: damage, and a knockback along the attacker's facing.
fn stab(i: usize, j: usize, raw: f32, forward: Vec3, knocks: bool, players: &mut [Player], ev: &mut [StepEvents]) {
    if players[i].team == players[j].team && !crate::config::cfg().friendly_fire {
        return;
    }
    let blocked = combat::shield_blocks(&players[j].target_state(), players[i].pos);
    let raw = if blocked { 0.0 } else { raw };
    let hurt = combat::hurt_by(i, j, raw, Damage::Melee { breach: 0 }, players, ev);
    if hurt.full {
        ev[i].full_hit_on = Some(j);
    }
    if knocks {
        combat::knock_back(&mut players[j], &[(KNOCKBACK, forward.x, forward.z)]);
    }
}

/// One tick of every levelled spear.
pub(crate) fn charge_all(players: &mut [Player], world: &BlockWorld, terrain: &Terrain, ev: &mut [StepEvents]) {
    for i in 0..players.len() {
        let p = &players[i];
        let stats = stats(&p.gear);
        if !p.alive() || p.using != Item::Spear || p.spear_ticks < stats.delay {
            continue;
        }
        let used = p.spear_ticks - stats.delay;
        let look = look_direction(p.yaw, p.pitch);
        let along = |v: Vec3| 20.0 * (v.x * look.x + v.y * look.y + v.z * look.z);
        let own_speed = along(p.move_speed());
        let sharpness = combat::weapon_for(Item::Spear, Item::Spear, &p.gear).sharpness_bonus;
        let eye = Vec3::new(p.pos.x, p.pos.y + EYE_HEIGHT, p.pos.z);
        let forward = p.forward();
        for j in touched(i, eye, look, players, world, terrain) {
            if players[i].speared.iter().any(|&(k, _)| k == j) {
                continue;
            }
            players[i].speared.push((j, CONTACT_COOLDOWN));
            let closing = (own_speed - along(players[j].move_speed())).max(0.0);
            let hurts = used <= stats.damage_ticks && closing >= MIN_CLOSING_SPEED;
            let knocks = used <= stats.knockback_ticks && own_speed >= MIN_KNOCKBACK_SPEED;
            if hurts || knocks {
                let raw = 1.0 + (closing * stats.damage_multiplier).floor() + sharpness;
                stab(i, j, if hurts { raw } else { 0.0 }, forward, knocks, players, ev);
            }
        }
    }
}
