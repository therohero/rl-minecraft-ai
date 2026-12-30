//! End crystals: entities on top of obsidian that explode when hit.

use crate::blocks::Cell;
use crate::physics::{Aabb, Vec3};
use crate::player::{half_trip_ticks, Player};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Crystal {
    pub id: u32,
    /// Bottom centre.
    pub pos: Vec3,
    /// Ticks since the server placed it.
    pub age: u32,
}

impl Crystal {
    pub fn on(base: Cell, id: u32) -> Self {
        let (x, z) = base.center_xz();
        Crystal { id, pos: Vec3::new(x, base.y as f32 + 1.0, z), age: 0 }
    }

    /// A crystal is 2 x 2 x 2, bigger than the block it stands on.
    pub fn hitbox(&self) -> Aabb {
        let p = self.pos;
        Aabb { min: Vec3::new(p.x - 1.0, p.y, p.z - 1.0), max: Vec3::new(p.x + 1.0, p.y + 2.0, p.z + 1.0) }
    }

    /// Nobody's client shows a crystal, not even that of the player who placed it, before
    /// the server says so.
    pub fn seen_by(&self, p: &Player) -> bool {
        self.age >= half_trip_ticks(p.delay_ms)
    }
}

/// The space a new crystal on `base` needs free of players and crystals.
pub(crate) fn needed_space(base: Cell) -> Aabb {
    let (x, y, z) = (base.x as f32, base.y as f32 + 1.0, base.z as f32);
    Aabb { min: Vec3::new(x, y, z), max: Vec3::new(x + 1.0, y + 2.0, z + 1.0) }
}
