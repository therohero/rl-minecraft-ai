//! Explosions: end crystals, respawn anchors, and the damage-free gusts of wind
//! charges and Wind Burst. A port of vanilla's `ServerExplosion`: damage and push by
//! distance and exposure, then the blocks that break.

use rand::rngs::StdRng;
use rand::Rng;

use crate::arena::StepEvents;
use crate::blocks::{BlockWorld, Cell};
use crate::combat::{self, Damage};
use crate::config::{cfg, Difficulty};
use crate::physics::{Aabb, Vec3, EYE_HEIGHT};
use crate::player::Player;
use crate::terrain::Terrain;

pub(crate) const CRYSTAL_RADIUS: f32 = 6.0;
pub(crate) const ANCHOR_RADIUS: f32 = 5.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Blast {
    pub center: Vec3,
    pub radius: f32,
    knockback: f32,
    damages: bool,
    /// Whoever a wind charge throws only falls as deep as where it caught them.
    softens_fall: bool,
    /// The player who caused it, and gets the credit.
    pub owner: usize,
}

impl Blast {
    /// A crystal or anchor.
    pub fn deadly(center: Vec3, radius: f32, owner: usize) -> Self {
        Blast { center, radius, knockback: 1.0, damages: true, softens_fall: false, owner }
    }

    /// Only pushes (Wind Burst).
    pub fn wind(center: Vec3, radius: f32, knockback: f32, owner: usize) -> Self {
        Blast { center, radius, knockback, damages: false, softens_fall: false, owner }
    }

    pub fn wind_charge(center: Vec3, owner: usize) -> Self {
        Blast { softens_fall: true, ..Blast::wind(center, 1.2, 1.22, owner) }
    }

    pub fn is_deadly(&self) -> bool {
        self.damages
    }

    /// Distance from the centre as a share of the reach; nothing happens past 1.
    fn relative_distance(&self, p: Vec3) -> f32 {
        let c = self.center;
        Vec3::new(p.x - c.x, p.y - c.y, p.z - c.z).length() / (2.0 * self.radius)
    }

    /// Whether anything at `p` is close enough to be hit.
    pub fn reaches(&self, p: Vec3) -> bool {
        self.relative_distance(p) <= 1.0
    }
}

/// Damage at `distance` (share of the reach) with `exposure` 0..1, before armour.
fn damage(radius: f32, distance: f32, exposure: f32) -> f32 {
    let power = (1.0 - distance) * exposure;
    let normal = (power * power + power) / 2.0 * 7.0 * 2.0 * radius + 1.0;
    match cfg().difficulty {
        Difficulty::Easy => normal.min(normal / 2.0 + 1.0),
        Difficulty::Normal => normal,
        Difficulty::Hard => normal * 1.5,
    }
}

/// Vanilla `getSeenPercent`: the share of a grid of points in the hitbox with a clear
/// line to the centre.
fn exposure(center: Vec3, hitbox: &Aabb, world: &BlockWorld, terrain: &Terrain) -> f32 {
    let size = [hitbox.max.x - hitbox.min.x, hitbox.max.y - hitbox.min.y, hitbox.max.z - hitbox.min.z];
    let step = size.map(|s| 1.0 / (s * 2.0 + 1.0));
    let count = step.map(|s| (1.0 / s + 1e-4).floor() as i32);
    // Vanilla centres the grid on x and z only.
    let offset = [0, 1, 2].map(|k| (1.0 - count[k] as f32 * step[k]) / 2.0);
    let (mut clear, mut total) = (0, 0);
    for ix in 0..=count[0] {
        for iy in 0..=count[1] {
            for iz in 0..=count[2] {
                let from = Vec3::new(
                    hitbox.min.x + ix as f32 * step[0] * size[0] + offset[0],
                    hitbox.min.y + iy as f32 * step[1] * size[1],
                    hitbox.min.z + iz as f32 * step[2] * size[2] + offset[2],
                );
                let to = Vec3::new(center.x - from.x, center.y - from.y, center.z - from.z);
                total += 1;
                // Not all the way: the centre lies on top of a block, which doesn't count.
                clear += !world.ray_blocked(from, to, 0.9999, terrain) as i32;
            }
        }
    }
    clear as f32 / total as f32
}

/// Hurt and push every player in reach.
pub(crate) fn hit_players(
    blast: &Blast,
    players: &mut [Player],
    world: &BlockWorld,
    terrain: &Terrain,
    ev: &mut [StepEvents],
) {
    for j in 0..players.len() {
        let p = &players[j];
        let distance = blast.relative_distance(p.pos);
        if !p.alive() || distance > 1.0 {
            continue;
        }
        let seen = exposure(blast.center, &Aabb::player_box(p.pos, p.hitbox_height()), world, terrain);
        let eye = Vec3::new(p.pos.x, p.pos.y + EYE_HEIGHT, p.pos.z);
        let away = Vec3::new(eye.x - blast.center.x, eye.y - blast.center.y, eye.z - blast.center.z);
        let blocked = combat::shield_blocks(&p.target_state(), blast.center);
        let protected = p.team == players[blast.owner].team && j != blast.owner && !cfg().friendly_fire;
        if blast.damages && !blocked && !protected {
            let raw = damage(blast.radius, distance, seen);
            combat::hurt_by(blast.owner, j, raw, Damage::Explosion, players, ev);
        }

        let p = &mut players[j];
        let resistance = p.armor.explosion_knockback_resistance.clamp(0.0, 1.0);
        let power = (1.0 - distance) * seen * blast.knockback * (1.0 - resistance);
        let len = away.length();
        if power > 0.0 && len > 1e-4 {
            p.push_by(Vec3::new(away.x / len * power, away.y / len * power, away.z / len * power));
        }
        if blast.softens_fall {
            p.ignore_fall_from_wind(p.pos.y);
        }
    }
}

/// Half the width of the cube of cells an explosion can break: through air, the
/// strongest ray of a crystal gets 10.4 blocks far.
const GRID_HALF: i32 = 11;
const GRID: usize = 2 * GRID_HALF as usize + 1;

/// Vanilla `calculateExplodedPositions`: rays to every point on the faces of a 16-cube,
/// each with a random strength that air and blocks use up.
pub(crate) fn break_blocks(blast: &Blast, world: &mut BlockWorld, terrain: &Terrain, rng: &mut StdRng) {
    const STEP: f32 = 0.3;
    let origin = Cell::of(blast.center).offset(-GRID_HALF, -GRID_HALF, -GRID_HALF);
    // What each cell takes off a ray, looked up once: NAN = not yet, 0 = air.
    let mut cost = vec![f32::NAN; GRID * GRID * GRID];
    let mut broken = vec![false; cost.len()];
    for face in 0..16 * 16 * 16 {
        let at = [face / 256, face / 16 % 16, face % 16];
        if !at.iter().any(|&k| k == 0 || k == 15) {
            continue;
        }
        let d = at.map(|k| k as f32 / 15.0 * 2.0 - 1.0);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let d = d.map(|v| v / len * STEP);
        let mut power = blast.radius * (0.7 + rng.gen::<f32>() * 0.6);
        let mut pos = blast.center;
        while power > 0.0 {
            let cell = Cell::of(pos);
            let (x, y, z) = (cell.x - origin.x, cell.y - origin.y, cell.z - origin.z);
            if [x, y, z].iter().any(|&k| k < 0 || k >= GRID as i32) {
                break;
            }
            let k = (x as usize * GRID + y as usize) * GRID + z as usize;
            if cost[k].is_nan() {
                cost[k] = world.blast_resistance(cell, terrain).map_or(0.0, |r| (r + 0.3) * STEP);
            }
            power -= cost[k];
            if power > 0.0 && cost[k] > 0.0 {
                broken[k] = true;
            }
            pos = Vec3::new(pos.x + d[0], pos.y + d[1], pos.z + d[2]);
            power -= 0.225;
        }
    }
    for (k, _) in broken.iter().enumerate().filter(|(_, &b)| b) {
        let (x, y, z) = (k / (GRID * GRID), k / GRID % GRID, k % GRID);
        world.blow_up(origin.offset(x as i32, y as i32, z as i32), terrain);
    }
}
