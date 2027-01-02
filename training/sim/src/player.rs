//! One player entity and its whole per-tick self-update: input handling
//! (look, hotbar, item use), movement + physics integration, the hunger /
//! saturation / exhaustion economy, environmental effects (cobweb / water /
//! lava), consumables, and damage application. `Arena::step` drives these in
//! order; melee attacks and projectiles live in `combat.rs` / `projectile.rs`.

use std::collections::VecDeque;

use crate::blocks::{BlockWorld, Cell};
use crate::collision;
use crate::combat::{self, Armor, Damage, TargetState};
use crate::config::{cfg, InputOrder};
use crate::effects::Effect;
use crate::kit::{Gear, Item, Loadout, HOTBAR_SLOTS, ITEM_COUNT, SWAP_HANDS_ACTION};
use crate::physics::*;
use crate::projectile::PendingShot;
use crate::protocol::Action;
use crate::terrain::Terrain;

/// How many past ticks of public state each player / projectile retains, so
/// an observer with a high ping sees others where they *were*, not where they
/// are (vanilla is client-authoritative for your own movement - only your
/// view of everyone else lags).
pub(crate) const MAX_DELAY_TICKS: usize = 8;

/// The slice of a player's state another player can observe. Snapshotted
/// every tick into `Player::history` so a laggy observer reads a stale copy.
#[derive(Clone, Copy)]
pub(crate) struct PublicSnapshot {
    pub pos: Vec3,
    pub vel: Vec3,
    /// Hitbox height at that tick (standing vs. crouched) - a laggy attacker
    /// raycasts against this stale box, not the target's current one.
    pub height: f32,
    pub hp: f32,
    /// `hurt_fraction`: the server tells every client about a full hit.
    pub hurt: f32,
    pub absorption: f32,
    /// 1.0 = shield actively blocking, else the raise fraction.
    pub shield: f32,
    pub eating: f32,
    pub sneaking: f32,
    pub held: Item,
    pub offhand: Item,
    pub gliding: bool,
}

/// Look `ping_ms` of latency back into a per-tick history ring and return the
/// index to read (`0` = current). Clamped to what the ring actually holds.
pub(crate) fn delay_back(len: usize, ping_ms: f32) -> usize {
    let ticks = ((ping_ms / 1000.0) / DT).round() as usize;
    ticks.min(MAX_DELAY_TICKS).min(len.saturating_sub(1))
}
/// How many ticks something takes between a client and the server: half of the
/// round trip that `ping_ms` is.
pub(crate) fn half_trip_ticks(ping_ms: f32) -> u32 {
    (ping_ms / 2000.0 / DT).round() as u32
}
/// A "fully charged" attack timer value, larger than any weapon recharge.
pub(crate) const FULLY_CHARGED: f32 = 10.0;
/// Vanilla food bar maximum, and the saturation a player spawns with.
pub(crate) const MAX_FOOD: f32 = 20.0;
pub(crate) const START_SATURATION: f32 = 5.0;

#[derive(Clone)]
pub struct Player {
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub hp: f32,
    /// Absorption ("extra hearts") on top of `hp`, soaked before HP.
    pub absorption: f32,
    pub on_ground: bool,
    /// This tick's move started on the ground, which is what picks its friction.
    ground_friction: bool,
    /// Knockback on its way to this player's client: ticks left, new velocity.
    pub(crate) incoming_knockback: Vec<(u32, Vec3)>,
    /// The same for what is added to the velocity instead of replacing it: explosions.
    pub(crate) incoming_push: Vec<(u32, Vec3)>,
    /// Landings the server hasn't heard of yet: ticks left, blocks fallen, height landed on.
    pending_falls: Vec<(u32, f32, f32)>,
    /// 0 = team A, 1 = team B.
    pub team: u8,

    // --- inventory / kit ---
    /// The kit's slot->item layout (index 0 = key 1).
    pub hotbar: [Item; HOTBAR_SLOTS],
    /// Currently selected physical hotbar slot.
    pub slot: usize,
    /// `hotbar[slot]` - what's actually in hand.
    pub held: Item,
    pub prev_held: Item,
    /// The held slot changed on the same tick as this step's action (feeds
    /// attribute swapping - see `cfg().attribute_swapping`).
    pub held_changed_this_step: bool,
    pub counts: [u32; ITEM_COUNT],
    pub arrows: u32,
    pub offhand: Item,
    /// The item in hand last tick: the attack charge starts over when it changes.
    last_main: Item,
    pub crossbow_loaded: bool,
    pub gear: Gear,
    pub armor: Armor,

    // --- mining (uhc pickaxe) ---
    /// The placed-block cell the player is currently breaking, if any. Clears
    /// when they stop holding `attack`, look away, or switch off the pickaxe.
    pub(crate) mining_cell: Option<Cell>,
    /// Progress on `mining_cell`, 0..1. Reaches 1.0 -> the block breaks.
    pub mining_progress: f32,

    // --- combat timers ---
    pub time_since_last_attack: f32,
    pub time_since_damage: f32,
    pub sprinting: bool,
    /// The server no longer counts this player as sprinting, see
    /// [`Player::sprint_hit_ready`].
    pub(crate) sprint_spent: bool,
    pub sneaking: bool,
    /// `jump` held this tick - `integrate` reads it for swim-up.
    jump_held: bool,
    /// Knockback arrived this tick while on the ground: a jump now is a jump reset.
    pub(crate) knocked: bool,
    pub shield_time: f32,
    pub shield_disabled_time: f32,
    pub hurt_time_left: f32,
    pub last_damage: f32,
    pub fall_distance: f32,
    /// Height of the last wind charge or mace smash: only what is fallen below it hurts,
    /// for as long as `fall_grace` runs and then until the next landing.
    fall_ignored_from: Option<f32>,
    fall_grace: u32,
    /// The last tick's move, in blocks.
    last_move: Vec3,
    /// Horizontal distance moved last tick (vanilla `walkDist` delta) - the
    /// sweep-attack "nearly stationary" check reads this, not current speed.
    pub dist_moved_last_tick: f32,
    pub burn_time_left: f32,
    burn_accum: f32,

    // --- hunger ---
    pub food: f32,
    pub saturation: f32,
    exhaustion: f32,
    regen_accum: f32,
    starve_accum: f32,

    // --- item-use state ---
    pub bow_draw: f32,
    pub crossbow_load: f32,
    pub eat_progress: f32,
    pub place_cooldown: f32,
    pub pearl_cooldown: f32,
    pub wind_cooldown: f32,
    /// Golden heads have a cooldown, golden apples don't.
    pub head_cooldown: f32,
    /// What `use_item` is being held down with.
    pub using: Item,
    /// Ticks until a held use button clicks again (vanilla `rightClickDelay`).
    use_delay: u32,
    /// The use button was down last tick.
    use_down: bool,
    /// Ticks the spear has been levelled at the enemy.
    pub spear_ticks: u32,
    /// Players hit by the levelled spear, and the ticks until it can hit them again.
    pub(crate) speared: Vec<(usize, u32)>,
    /// Totems that saved this player this match.
    pub totems_popped: u32,
    /// An elytra is worn instead of the chestplate.
    pub elytra_on: bool,
    pub gliding: bool,
    /// Ticks the current rocket keeps pushing.
    pub rocket_ticks: u32,
    /// Remaining post-swap attack/use lockout (seconds). Only set under the
    /// `modern` input order; see `InputOrder`.
    pub swap_lockout: f32,
    pub regen_time_left: f32,
    regen_rate: f32,
    absorption_time_left: f32,
    pub(crate) pending_shot: Option<PendingShot>,
    pub(crate) pending_place: Option<Item>,
    /// A splash potion the policy released this tick, thrown by `Arena::step`.
    pub(crate) pending_throw: Option<Item>,

    /// Active potion / status effects (see `effects.rs`).
    pub effects: crate::effects::StatusEffects,

    /// This match's baseline connection latency (ms), rolled once per match.
    pub(crate) base_ping_ms: f32,
    /// `base_ping_ms` plus this tick's small jitter - what the observation
    /// reports.
    pub ping_ms: f32,
    /// The latency everything really has this tick: `ping_ms`, plus the current
    /// lag spike.
    pub(crate) delay_ms: f32,
    /// The current lag spike: its extra latency, and how many ticks it lasts.
    pub(crate) spike_ms: f32,
    pub(crate) spike_ticks: u32,
    /// Ring of the last `MAX_DELAY_TICKS + 1` public snapshots (newest last).
    pub(crate) history: VecDeque<PublicSnapshot>,
}

impl Player {
    /// A fresh player for `team`, with placeholder state - `respawn` fills in
    /// the position, orientation and kit for each match.
    pub(crate) fn new(team: u8) -> Player {
        Player {
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            hp: combat::MAX_HP,
            absorption: 0.0,
            on_ground: true,
            ground_friction: true,
            incoming_knockback: Vec::new(),
            incoming_push: Vec::new(),
            pending_falls: Vec::new(),
            team,
            hotbar: [Item::Empty; HOTBAR_SLOTS],
            slot: 0,
            held: Item::Sword,
            prev_held: Item::Sword,
            held_changed_this_step: false,
            counts: [0; ITEM_COUNT],
            arrows: 0,
            offhand: Item::Empty,
            last_main: Item::Sword,
            crossbow_loaded: false,
            gear: Gear::default(),
            armor: Armor { points: 20.0, toughness: 8.0, protection_epf: 14.0, ..Armor::default() },
            mining_cell: None,
            mining_progress: 0.0,
            time_since_last_attack: FULLY_CHARGED,
            time_since_damage: FULLY_CHARGED,
            sprinting: false,
            sprint_spent: false,
            sneaking: false,
            jump_held: false,
            knocked: false,
            shield_time: 0.0,
            shield_disabled_time: 0.0,
            hurt_time_left: 0.0,
            last_damage: 0.0,
            fall_distance: 0.0,
            fall_ignored_from: None,
            fall_grace: 0,
            last_move: Vec3::ZERO,
            dist_moved_last_tick: 0.0,
            burn_time_left: 0.0,
            burn_accum: 0.0,
            food: MAX_FOOD,
            saturation: START_SATURATION,
            exhaustion: 0.0,
            regen_accum: 0.0,
            starve_accum: 0.0,
            bow_draw: 0.0,
            crossbow_load: 0.0,
            eat_progress: 0.0,
            place_cooldown: 0.0,
            pearl_cooldown: 0.0,
            wind_cooldown: 0.0,
            head_cooldown: 0.0,
            using: Item::Empty,
            use_delay: 0,
            use_down: false,
            spear_ticks: 0,
            speared: Vec::new(),
            totems_popped: 0,
            elytra_on: false,
            gliding: false,
            rocket_ticks: 0,
            swap_lockout: 0.0,
            regen_time_left: 0.0,
            regen_rate: 0.0,
            absorption_time_left: 0.0,
            pending_shot: None,
            pending_place: None,
            pending_throw: None,
            effects: crate::effects::StatusEffects::default(),
            base_ping_ms: cfg().min_ping_ms,
            ping_ms: cfg().min_ping_ms,
            delay_ms: cfg().min_ping_ms,
            spike_ms: 0.0,
            spike_ticks: 0,
            history: VecDeque::new(),
        }
    }

    /// Whether a hit now counts as a sprint hit. A sprint hit ends the sprint on
    /// the server, but a client that keeps holding W restarts it before it
    /// reports the change, so the server is never told. It counts again only
    /// after the sprint really stopped for a tick: the W-tap or S-tap. Until then
    /// the player also only walks, because the server took the speed away.
    pub(crate) fn sprint_hit_ready(&self) -> bool {
        self.sprinting && !self.sprint_spent
    }

    /// Reset every per-match field: drop the player at `pos` facing `yaw`
    /// with a full HP bar and the kit `l`.
    pub(crate) fn respawn(&mut self, pos: Vec3, yaw: f32, l: &Loadout) {
        self.pos = pos;
        self.yaw = yaw;
        self.pitch = 0.0;
        self.vel = Vec3::ZERO;
        self.hp = combat::MAX_HP;
        self.absorption = 0.0;
        self.on_ground = true;
        self.ground_friction = true;
        self.incoming_knockback.clear();
        self.incoming_push.clear();
        self.pending_falls.clear();
        self.spike_ms = 0.0;
        self.spike_ticks = 0;
        self.time_since_last_attack = FULLY_CHARGED;
        self.time_since_damage = FULLY_CHARGED;
        self.sprinting = false;
        self.sprint_spent = false;
        self.sneaking = false;
        self.jump_held = false;
        self.knocked = false;
        self.food = MAX_FOOD;
        self.saturation = START_SATURATION;
        self.exhaustion = 0.0;
        self.regen_accum = 0.0;
        self.starve_accum = 0.0;
        self.last_move = Vec3::ZERO;
        self.dist_moved_last_tick = 0.0;
        self.shield_time = 0.0;
        self.shield_disabled_time = 0.0;
        self.hurt_time_left = 0.0;
        self.last_damage = 0.0;
        self.fall_distance = 0.0;
        self.fall_ignored_from = None;
        self.fall_grace = 0;
        self.burn_time_left = 0.0;
        self.burn_accum = 0.0;
        self.bow_draw = 0.0;
        self.crossbow_load = 0.0;
        self.eat_progress = 0.0;
        self.place_cooldown = 0.0;
        self.pearl_cooldown = 0.0;
        self.head_cooldown = 0.0;
        self.wind_cooldown = 0.0;
        self.using = Item::Empty;
        self.use_delay = 0;
        self.use_down = false;
        self.spear_ticks = 0;
        self.speared.clear();
        self.totems_popped = 0;
        self.elytra_on = false;
        self.gliding = false;
        self.rocket_ticks = 0;
        self.swap_lockout = 0.0;
        self.regen_time_left = 0.0;
        self.regen_rate = 0.0;
        self.absorption_time_left = 0.0;
        self.pending_shot = None;
        self.pending_place = None;
        self.pending_throw = None;
        self.effects.clear();
        for (effect, amplifier) in l.start_effects.iter().filter_map(|&item| Effect::from_splash_item(item)) {
            self.effects.apply(effect, amplifier, (effect.splash_seconds() / DT) as u32);
        }
        self.history.clear();
        // Kit-derived state.
        self.hotbar = l.hotbar;
        self.slot = l.default_slot;
        self.held = l.default_held;
        self.prev_held = l.default_held;
        self.held_changed_this_step = false;
        self.counts = l.counts;
        self.arrows = l.arrows;
        self.offhand = l.offhand;
        self.last_main = l.default_held;
        self.crossbow_loaded = l.crossbow_preloaded;
        self.gear = l.gear;
        self.armor = l.armor;
        self.mining_cell = None;
        self.mining_progress = 0.0;
    }

    pub(crate) fn alive(&self) -> bool {
        self.hp > 0.0
    }

    /// In either hand.
    pub(crate) fn holds(&self, item: Item) -> bool {
        (self.held == item || self.offhand == item) && self.counts[item.index()] > 0
    }

    pub(crate) fn shield_available(&self) -> bool {
        self.holds(Item::Shield) && self.shield_disabled_time <= 0.0
    }

    /// Shield actually blocking right now (in hand long enough, not disabled).
    pub(crate) fn shield_up(&self) -> bool {
        self.shield_available() && self.shield_time >= cfg().combat.shield_raise_seconds
    }

    pub(crate) fn shield_fraction(&self) -> f32 {
        if !self.shield_available() {
            return 0.0;
        }
        (self.shield_time / cfg().combat.shield_raise_seconds).clamp(0.0, 1.0)
    }

    pub(crate) fn hurt_fraction(&self) -> f32 {
        let w = cfg().combat.hurt_invulnerability_seconds;
        if w > 0.0 {
            (self.hurt_time_left / w).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    pub(crate) fn eating(&self) -> bool {
        self.eat_progress > 0.0
    }

    /// Eating progress 0..1 (0 for a non-food held item).
    pub(crate) fn eat_fraction(&self) -> f32 {
        (self.eat_progress / eat_seconds(self.using).max(1e-3)).clamp(0.0, 1.0)
    }

    pub(crate) fn forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, self.yaw.cos())
    }

    pub(crate) fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin())
    }

    #[cfg(test)]
    pub(crate) fn horizontal_speed(&self) -> f32 {
        (self.vel.x * self.vel.x + self.vel.z * self.vel.z).sqrt()
    }

    pub(crate) fn hitbox_height(&self) -> f32 {
        if self.sneaking {
            cfg().combat.sneak_hitbox_height
        } else {
            PLAYER_HEIGHT
        }
    }

    pub(crate) fn held_weapon_recharge(&self) -> f32 {
        combat::weapon_for(self.held, self.held, &self.gear).recharge_seconds
    }

    /// The read-only slice of state a melee/projectile hit resolves against.
    pub(crate) fn target_state(&self) -> TargetState {
        TargetState { pos: self.pos, yaw: self.yaw, shield_up: self.shield_up() }
    }

    /// Take `raw` damage in vanilla's order (`LivingEntity.hurtServer`): the hurt timer
    /// first, on the damage before armour, then armour, absorption and health, and a totem
    /// if that was deadly. A shield has to be dealt with before.
    pub(crate) fn hurt(&mut self, raw: f32, kind: Damage) -> Hurt {
        if raw <= 0.0 || !self.alive() || (kind.is_fire() && self.effects.fire_immune()) {
            return Hurt::default();
        }
        let (applied, last_damage, full) = combat::apply_iframes(raw, self.hurt_time_left, self.last_damage);
        if applied <= 0.0 {
            return Hurt::default();
        }
        if full {
            self.hurt_time_left = cfg().combat.hurt_invulnerability_seconds;
        }
        self.last_damage = last_damage;
        self.time_since_damage = 0.0;

        let damage = kind.after_armor(applied, &self.armor);
        let lost = damage.min(self.hp + self.absorption);
        let absorbed = damage.min(self.absorption);
        self.absorption -= absorbed;
        self.hp = (self.hp - (damage - absorbed)).max(0.0);
        if self.hp <= 0.0 {
            self.pop_totem();
        }
        Hurt { landed: true, full, lost }
    }

    /// Vanilla `checkTotemDeathProtection`: the main hand's totem goes first.
    fn pop_totem(&mut self) {
        if !self.holds(Item::Totem) {
            return;
        }
        self.consume(Item::Totem);
        self.totems_popped += 1;
        self.hp = 1.0;
        self.effects.clear();
        self.effects.apply(Effect::Regeneration, 1, 900);
        self.effects.apply(Effect::FireResistance, 0, 800);
        self.regen_time_left = 0.0;
        self.absorption = 8.0;
        self.absorption_time_left = 5.0;
    }

    pub(crate) fn heal(&mut self, hp: f32) {
        self.hp = (self.hp + hp).min(combat::MAX_HP);
    }

    /// A push from the server that adds to the velocity, on its way to the client.
    pub(crate) fn push_by(&mut self, push: Vec3) {
        self.incoming_push.push((half_trip_ticks(self.delay_ms), push));
    }

    /// A push the server sends as a new velocity. It doesn't know how fast a player runs.
    pub(crate) fn shove(&mut self, push: Vec3) {
        let vel = Vec3::new(push.x, self.vel.y + push.y, push.z);
        self.incoming_knockback.push((half_trip_ticks(self.delay_ms), vel));
    }

    /// Vanilla `setIgnoreFallDamageFromCurrentImpulse`.
    pub(crate) fn ignore_fall_from(&mut self, y: f32) {
        self.fall_ignored_from = Some(self.fall_ignored_from.filter(|&old| old <= y).unwrap_or(y));
        self.fall_grace = 40;
    }

    /// A wind charge replaces the height that an earlier one set.
    pub(crate) fn ignore_fall_from_wind(&mut self, y: f32) {
        self.fall_ignored_from = Some(y);
        self.fall_grace = 40;
    }

    /// The server took back `fallen` blocks of this fall. If the player has landed since,
    /// that landing gets shorter.
    pub(crate) fn forget_fall(&mut self, fallen: f32) {
        self.fall_distance = (self.fall_distance - fallen).max(0.0);
        for fall in &mut self.pending_falls {
            fall.1 -= fallen;
        }
    }

    /// Landings that reach the server this tick. Returns the health they cost.
    pub(crate) fn land_falls(&mut self) -> f32 {
        let mut lost = 0.0;
        for (ticks_left, mut fallen, y) in std::mem::take(&mut self.pending_falls) {
            if ticks_left > 0 {
                self.pending_falls.push((ticks_left - 1, fallen, y));
                continue;
            }
            if let Some(from) = self.fall_ignored_from {
                fallen = fallen.min(from - y);
                if fallen <= 0.0 || self.fall_grace == 0 {
                    self.fall_ignored_from = None;
                }
            }
            let damage = (fallen + 1e-4 - FALL_DAMAGE_SAFE_DISTANCE).floor();
            if damage > 0.0 {
                self.fall_ignored_from = None;
                lost += self.hurt(damage, Damage::Fall).lost;
            }
        }
        lost
    }

    /// An ender pearl lands: the player is there, without speed or fall.
    pub(crate) fn teleport(&mut self, to: Vec3) -> Hurt {
        self.pos = to;
        self.vel = Vec3::ZERO;
        self.on_ground = false;
        self.fall_distance = 0.0;
        self.fall_ignored_from = None;
        self.pending_falls.clear();
        self.incoming_knockback.clear();
        self.incoming_push.clear();
        self.hurt(5.0, Damage::EnderPearl)
    }

    /// The use button counts as a click this tick: freshly pressed, or held down for
    /// another 4 ticks.
    pub(crate) fn clicks_use(&self, use_item: bool) -> bool {
        use_item && self.swap_lockout <= 0.0 && (!self.use_down || self.use_delay == 0)
    }

    #[cfg(test)]
    pub(crate) fn use_released_for_test(&mut self) {
        self.use_down = false;
    }

    /// Which hand's item a use goes to: the off-hand's only if the main hand's does nothing.
    fn item_to_use(&self) -> Item {
        let works = |item: Item| {
            let owned = self.counts[item.index()] > 0;
            match item {
                Item::Steak => owned && self.food < MAX_FOOD,
                Item::GoldenHead => owned && self.head_cooldown <= 0.0,
                Item::Shield => self.shield_available(),
                Item::FireworkRocket => owned && self.gliding,
                Item::Spear | Item::Elytra => owned,
                _ => {
                    item.is_ranged()
                        || owned && (item.is_food() || item.is_placeable() || item.is_splash_potion() || item.is_throwable())
                }
            }
        };
        [self.held, self.offhand].into_iter().find(|&i| works(i)).unwrap_or(Item::Empty)
    }

    /// Keep `left(have)` of each of the `items` in the inventory, as if the others were used.
    /// For items that are not on the hotbar.
    pub(crate) fn spend_potions(&mut self, items: &[Item], mut left: impl FnMut(u32) -> u32) {
        for &item in items {
            debug_assert!(!self.hotbar.contains(&item), "{item:?} would stay on the hotbar");
            let count = &mut self.counts[item.index()];
            *count = left(*count).min(*count);
        }
    }

    /// One less of `item`, out of the hand that used it; an emptied off-hand or hotbar
    /// slot is cleared.
    pub(crate) fn consume(&mut self, item: Item) {
        let left = &mut self.counts[item.index()];
        *left = left.saturating_sub(1);
        if !item.stacks() {
            if self.held == item {
                self.hotbar[self.slot] = Item::Empty;
                self.held = Item::Empty;
            } else if self.offhand == item {
                self.offhand = Item::Empty;
            }
            return;
        }
        if *left > 0 {
            return;
        }
        if self.offhand == item {
            self.offhand = Item::Empty;
        }
        if self.held == item {
            // Out of it: fall back to the sword slot.
            self.slot = fallback_slot(self);
            self.held = self.hotbar[self.slot];
            self.prev_held = self.held;
        }
    }

    /// Stop whatever the use button was doing.
    fn stop_using(&mut self) {
        self.using = Item::Empty;
        self.shield_time = 0.0;
        self.bow_draw = 0.0;
        self.crossbow_load = 0.0;
        self.eat_progress = 0.0;
        self.spear_ticks = 0;
        self.speared.clear();
    }

    /// Swap the worn chestplate and an elytra. The chestplate is 8 of the armour's points,
    /// 3 of netherite's toughness, its Protection IV and 0.1 knockback resistance.
    fn swap_chestplate(&mut self) {
        let sign = if self.elytra_on { 1.0 } else { -1.0 };
        self.armor.points += sign * 8.0;
        self.armor.toughness += sign * if self.gear.netherite { 3.0 } else { 2.0 };
        self.armor.protection_epf += sign * 4.0;
        self.armor.knockback_resistance += sign * if self.gear.netherite { 0.1 } else { 0.0 };
        self.elytra_on = !self.elytra_on;
        self.gliding = false;
    }
}

/// What a hit did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Hurt {
    /// The hurt timer let (part of) it through.
    pub landed: bool,
    /// It opened a new hurt window, so it also knocks back.
    pub full: bool,
    /// Health and absorption lost.
    pub lost: f32,
}

/// Vanilla exhaustion: at `exhaustion_per_unit` accumulated, spend 1
/// saturation, or 1 food once saturation is gone.
pub(crate) fn add_exhaustion(p: &mut Player, amount: f32) {
    let c = &cfg().combat;
    p.exhaustion += amount;
    while p.exhaustion >= c.exhaustion_per_unit {
        p.exhaustion -= c.exhaustion_per_unit;
        if p.saturation > 0.0 {
            p.saturation = (p.saturation - 1.0).max(0.0);
        } else {
            p.food = (p.food - 1.0).max(0.0);
        }
    }
}

fn eat_seconds(item: Item) -> f32 {
    match item {
        Item::GoldenApple => cfg().combat.golden_apple_eat_seconds,
        Item::GoldenHead => cfg().combat.golden_head_eat_seconds,
        Item::Steak => 1.6,
        // Splash potions can also be *drunk* (sneak + hold use_item): the
        // same timed-consume machinery as eating, so `self_eating` in the
        // observation covers it and movement slows while drinking.
        _ if item.is_splash_potion() => cfg().combat.potion_drink_seconds,
        _ => f32::INFINITY,
    }
}

/// A drunk splash potion finishes: apply its effect to the drinker at full
/// strength (instant magnitude, or the splash duration scaled by
/// `drink_duration_multiplier`).
fn finish_drinking(p: &mut Player, item: Item) {
    p.eat_progress = 0.0;
    let Some((effect, amplifier)) = Effect::from_splash_item(item) else { return };
    p.consume(item);
    match effect {
        Effect::InstantHealth => p.heal(effect.instant_magnitude(amplifier)),
        Effect::InstantDamage => {
            p.hurt(effect.instant_magnitude(amplifier), Damage::Magic);
        }
        _ => {
            let secs = effect.splash_seconds() * cfg().combat.drink_duration_multiplier;
            p.effects.apply(effect, amplifier, (secs / DT) as u32);
        }
    }
}

/// Food finishes. A golden apple / head has **no instant heal** - the HP comes back over
/// time via Regeneration - plus an immediate absorption bump. The golden head's Regen
/// ticks at twice the apple's rate (`golden_head_regen_rate`).
fn finish_eating(p: &mut Player, item: Item) {
    let c = &cfg().combat;
    p.eat_progress = 0.0;
    p.consume(item);
    if item == Item::GoldenHead {
        p.head_cooldown = c.golden_head_cooldown_seconds;
    }
    let (absorb, regen_s, regen_r, food, sat) = match item {
        Item::Steak => (0.0, 0.0, 0.0, 8.0, 12.8),
        Item::GoldenHead => (
            c.golden_head_absorption,
            c.golden_head_regen_seconds,
            c.golden_head_regen_rate,
            c.golden_head_food,
            c.golden_head_saturation,
        ),
        _ => (
            c.golden_apple_absorption,
            c.golden_apple_regen_seconds,
            c.golden_apple_regen_rate,
            c.golden_apple_food,
            c.golden_apple_saturation,
        ),
    };
    if absorb > 0.0 {
        p.absorption = p.absorption.max(absorb);
        p.absorption_time_left = p.absorption_time_left.max(120.0);
    }
    p.regen_time_left = p.regen_time_left.max(regen_s);
    p.regen_rate = p.regen_rate.max(regen_r);
    p.food = (p.food + food).min(MAX_FOOD);
    p.saturation = (p.saturation + sat).min(p.food);
    p.regen_accum = 0.0;
}

/// Where the selected slot lands when the held item is used up: the sword
/// slot if the kit still has a sword, otherwise the first empty slot,
/// otherwise slot 0.
fn fallback_slot(p: &Player) -> usize {
    if let Some(i) = p.hotbar.iter().position(|&it| it.is_sword() && p.counts[it.index()] > 0) {
        return i;
    }
    p.hotbar.iter().position(|&it| it == Item::Empty).unwrap_or(0)
}

/// The first half of a tick's input, before the player attacks or moves: look,
/// and hotbar select / hotkey.
pub(crate) fn apply_look_and_hotbar(p: &mut Player, action: &Action) {
    let max_look = cfg().max_look_delta;
    p.yaw += clamp(action.yaw_delta, -max_look, max_look);
    p.pitch = clamp(p.pitch + clamp(action.pitch_delta, -max_look, max_look), -MAX_PITCH, MAX_PITCH);
    if p.swap_lockout > 0.0 {
        p.swap_lockout = (p.swap_lockout - DT).max(0.0);
    }
    apply_hotbar_action(p, action.slot);
}

/// The second half: item use (shield / bow / crossbow / eat / place), then
/// movement intent (walk / sprint / sneak / jump). Queued shots / placements land in `pending_shot` / `pending_place`
/// for `Arena::step` to act on.
pub(crate) fn apply_use_and_movement(p: &mut Player, action: &Action) {
    let c = &cfg().combat;
    // Decay per-step timers.
    for timer in [
        &mut p.shield_disabled_time,
        &mut p.place_cooldown,
        &mut p.pearl_cooldown,
        &mut p.wind_cooldown,
        &mut p.head_cooldown,
    ] {
        *timer = (*timer - DT).max(0.0);
    }
    p.speared.retain_mut(|(_, ticks)| {
        *ticks = ticks.saturating_sub(1);
        *ticks > 0
    });

    // --- what does "use item" do? ---
    // Switching items ends what was being used, so a button that was already down has to
    // be released first. The modern input order additionally locks out use while
    // `swap_lockout` runs (and attack too, gated in `step`).
    let use_now = action.use_item && p.swap_lockout <= 0.0 && !(p.held_changed_this_step && p.use_down);
    let click = use_now && p.clicks_use(action.use_item);
    p.use_delay = p.use_delay.saturating_sub(1);
    p.pending_shot = None;
    p.pending_place = None;
    p.pending_throw = None;

    let mut shielding = false;
    let was_using = p.using;
    // Letting go fires the bow, so it still counts as used for this tick.
    let item = if use_now || p.bow_draw > 0.0 { p.item_to_use() } else { Item::Empty };
    if item != was_using {
        p.stop_using();
        p.using = item;
    }
    match item {
        Item::Bow => use_bow(p, use_now),
        Item::Crossbow => use_crossbow(p, click),
        Item::Shield => {
            p.shield_time += DT;
            shielding = p.shield_up();
        }
        Item::Spear => p.spear_ticks += 1,
        Item::Elytra if click => p.swap_chestplate(),
        Item::FireworkRocket if click => {
            p.consume(item);
            // Vanilla: 10 ticks per gunpowder plus two small rolls; their average.
            p.rocket_ticks = 16;
        }
        _ if item.is_food() => {
            p.eat_progress += DT;
            if p.eat_progress >= eat_seconds(item) {
                finish_eating(p, item);
            }
        }
        _ if item.is_placeable() && click => p.pending_place = Some(item),
        _ if item.is_throwable() && click => {
            let ready = if item == Item::EnderPearl { p.pearl_cooldown <= 0.0 } else { p.wind_cooldown <= 0.0 };
            if ready {
                p.pending_throw = Some(item);
            }
        }
        // Not vanilla, which only throws splash potions: off unless a config sets how
        // long drinking takes.
        _ if item.is_splash_potion() && action.sneak && c.potion_drink_seconds > 0.0 => {
            p.eat_progress += DT;
            if p.eat_progress >= eat_seconds(item) {
                finish_drinking(p, item);
            }
        }
        _ if item.is_splash_potion() && click => p.pending_throw = Some(item),
        _ => {}
    }
    if click {
        p.use_delay = USE_REPEAT_TICKS;
    }
    p.use_down = action.use_item;

    // --- movement ---
    let jump_was_held = std::mem::replace(&mut p.jump_held, action.jump);
    p.sneaking = action.sneak;

    let mut move_x = clamp(action.move_x, -1.0, 1.0);
    let mut move_z = clamp(action.move_z, -1.0, 1.0);
    if cfg().movement_keys {
        move_x = key(move_x);
        move_z = key(move_z);
    }
    let input_len = (move_x * move_x + move_z * move_z).sqrt();
    if input_len > 1.0 {
        move_x /= input_len;
        move_z /= input_len;
    }
    // What `modifyInputSpeedForSquareMovement` makes of a slowed input: a diagonal
    // reaches the edge of the unit square, sqrt(2) further out than a straight key.
    let longest = move_x.abs().max(move_z.abs());
    let square = if longest > 0.0 { move_x.hypot(move_z) / longest } else { 1.0 };
    // No sprinting while shielding, eating, drawing a bow, crouched, or too
    // hungry to start (vanilla: food <= 6).
    // A levelled spear is the exception: you can sprint with it.
    let slowed_by_item = p.eating() || p.bow_draw > 0.0 || p.crossbow_load > 0.0;
    let busy = shielding || slowed_by_item || p.sneaking;
    p.sprinting = action.sprint
        && !busy
        && move_z > cfg().sprint_forward_threshold
        && p.food > c.min_food_to_sprint;
    p.sprint_spent &= p.sprinting;

    p.ground_friction = p.on_ground;
    // Speed / Slowness scale the movement attribute, which only counts on the ground.
    let mut accel = if p.on_ground {
        let walk = if p.sprint_hit_ready() { SPRINT_ACCEL_PER_TICK } else { WALK_ACCEL_PER_TICK };
        walk * p.effects.move_multiplier()
    } else if p.sprinting {
        SPRINT_AIR_ACCEL_PER_TICK
    } else {
        AIR_ACCEL_PER_TICK
    };
    let mut input_scale = KEY_INPUT_SCALE;
    if shielding {
        input_scale *= c.shield_move_multiplier;
    } else if slowed_by_item {
        input_scale *= USE_ITEM_MOVE_MULTIPLIER;
    } else if p.sneaking {
        input_scale *= (c.sneak_speed_multiplier + 0.15 * p.gear.swift_sneak as f32).min(1.0);
    }
    accel *= (input_scale * square).min(1.0);
    let fwd = p.forward();
    let right = p.right();
    if !p.gliding {
        p.vel.x += (fwd.x * move_z + right.x * move_x) * accel;
        p.vel.z += (fwd.z * move_z + right.z * move_x) * accel;
    }

    if !p.on_ground && action.jump && !jump_was_held && p.elytra_on {
        p.gliding = true;
    }
    if p.on_ground && action.jump {
        p.vel.y = JUMP_VELOCITY_PER_TICK;
        p.on_ground = false;
        add_exhaustion(p, if p.sprinting { c.sprint_jump_exhaustion } else { c.jump_exhaustion });
        if p.sprinting {
            p.vel.x += fwd.x * SPRINT_JUMP_BOOST;
            p.vel.z += fwd.z * SPRINT_JUMP_BOOST;
        }
    }

    p.time_since_last_attack += DT;
    if p.last_main != p.held {
        p.last_main = p.held;
        p.time_since_last_attack = 0.0;
    }
}

/// Ticks between the clicks of a use button that is held down.
const USE_REPEAT_TICKS: u32 = 4;

fn use_bow(p: &mut Player, drawing: bool) {
    let c = &cfg().combat;
    if drawing {
        p.bow_draw = (p.bow_draw + DT).min(c.bow_max_draw_seconds);
        return;
    }
    // Release: fire if charged past the minimum and we have ammo. Vanilla
    // `BowItem::getPowerForTime`: with the draw time `t` in seconds,
    // `charge = (t^2 + 2t) / 3`, clamped to 1.
    let t = std::mem::replace(&mut p.bow_draw, 0.0);
    let charge = ((t * t + 2.0 * t) / 3.0).min(1.0);
    if charge >= c.bow_min_draw_fraction && p.arrows > 0 {
        // Vanilla arrow damage is `ceil(speed * base)` at impact; Power adds
        // `level*0.5 + 0.5` to `base`.
        let power = if p.gear.power > 0 { p.gear.power as f32 * c.power_per_level + 0.5 } else { 0.0 };
        p.pending_shot = Some(PendingShot {
            speed: c.arrow_max_speed * charge,
            base_damage: c.arrow_damage_per_speed + power,
            piercing: 0,
            crossbow: false,
            flame: p.gear.flame > 0,
            punch: p.gear.punch,
        });
    }
}

/// Hold to load, let go, click to shoot.
fn use_crossbow(p: &mut Player, click: bool) {
    let c = &cfg().combat;
    if p.crossbow_loaded {
        if click {
            p.pending_shot = Some(PendingShot {
                speed: c.crossbow_arrow_speed,
                base_damage: c.arrow_damage_per_speed,
                piercing: (c.piercing_per_level * p.gear.piercing) as i32,
                crossbow: true,
                flame: false,
                punch: 0,
            });
        }
    } else if p.arrows > 0 {
        p.crossbow_load += DT;
        let load_seconds = (c.crossbow_load_seconds - 0.25 * p.gear.quick_charge as f32).max(DT);
        if p.crossbow_load >= load_seconds - 1e-4 {
            p.crossbow_loaded = true;
            p.arrows -= 1;
            p.crossbow_load = 0.0;
            // The next click comes from a new press.
            p.use_delay = u32::MAX;
        }
    }
}

/// Vanilla `UseEffects.DEFAULT`: how much using an item slows you.
const USE_ITEM_MOVE_MULTIPLIER: f32 = 0.2;

/// Both halves of a tick's input at once.
#[cfg(test)]
pub(crate) fn apply_input(p: &mut Player, action: &Action) {
    apply_look_and_hotbar(p, action);
    apply_use_and_movement(p, action);
}

/// Movement input below this presses no key (both live clients' dead zone).
pub(crate) const MOVE_DEAD_ZONE: f32 = 0.25;

/// An analog movement input as a key press: -1, 0 or 1.
pub(crate) fn key(input: f32) -> f32 {
    if input.abs() > MOVE_DEAD_ZONE { input.signum() } else { 0.0 }
}

/// The held-slot action: `0..HOTBAR_SLOTS` selects a physical slot;
/// `HOTBAR_SLOTS..` hotkeys `Item` id `(slot - HOTBAR_SLOTS)` into the
/// selected slot (one hotbar op per tick). A hotkey'd item only needs to be
/// owned (`counts > 0`); a displaced item stays in `counts` off-hotbar, so
/// the policy can swap it back and still sees it in the `inventory` block.
fn apply_hotbar_action(p: &mut Player, slot_action: usize) {
    let c = &cfg().combat;
    let modern = cfg().input_order == InputOrder::Modern;
    p.held_changed_this_step = false;

    let hotbar_changed = if slot_action < HOTBAR_SLOTS {
        // Select a physical slot.
        let changed = slot_action != p.slot;
        p.slot = slot_action;
        changed
    } else if slot_action == SWAP_HANDS_ACTION {
        let main = p.hotbar[p.slot];
        p.hotbar[p.slot] = std::mem::replace(&mut p.offhand, main);
        main != p.hotbar[p.slot]
    } else {
        // Hotkey an item into the selected slot.
        let item = Item::from_index(slot_action - HOTBAR_SLOTS);
        // Only what doesn't stack can be in several places at once.
        let on_bar = p.hotbar.iter().position(|&it| it == item);
        let placed = p.hotbar.iter().chain([&p.offhand]).filter(|&&it| it == item).count();
        let in_inventory = if item.stacks() { placed == 0 } else { p.counts[item.index()] as usize > placed };
        let owned = item == Item::Empty || p.counts[item.index()] > 0 && (in_inventory || on_bar.is_some());
        if owned && p.hotbar[p.slot] != item {
            if let Some(k) = on_bar.filter(|_| !in_inventory) {
                p.hotbar[k] = p.hotbar[p.slot]; // swap the two slots
            }
            p.hotbar[p.slot] = item;
            true
        } else {
            false
        }
    };
    if !hotbar_changed {
        return;
    }

    p.prev_held = p.held;
    p.held = p.hotbar[p.slot];
    p.held_changed_this_step = true;
    // A hotbar op cancels whatever was being used: the shield drops, the bow
    // draw / crossbow load / eating all reset, and the use input must rise
    // again before anything new starts.
    p.stop_using();
    if modern {
        // 26.2-pre-2 input order: the swap resolves after attack/use, so
        // nothing lands on the swap tick - model it as a lockout.
        p.swap_lockout = c.swap_lockout_seconds;
    }
}

/// Integrate one tick of physics in vanilla's order (`LivingEntity.travel`): a
/// per-axis AABB move against the voxel world (`collision::move_with_collision`,
/// with the 0.6 step-up and the sneak edge back-off), `on_ground` / fall-damage
/// derivation, *then* gravity or buoyant swim and drag for the next tick, the
/// arena-rim clamp, and the sprint hunger cost.
/// A landing goes to `pending_falls`. Returns the health lost by flying into a wall.
/// `scratch` is a reused collision-candidate buffer.
pub(crate) fn integrate(
    p: &mut Player,
    terrain: &Terrain,
    world: &BlockWorld,
    contact: crate::blocks::Contact,
    scratch: &mut Vec<Aabb>,
) -> f32 {
    let c = &cfg().combat;
    let prev = p.pos;

    // A cobweb / water zeroes fall distance every tick you're in it - that
    // (plus the harder vertical crush in `apply_block_effects`) is why they
    // negate fall damage. The caller already sampled the pre-move contact
    // (also used for `submerged`), so reuse it rather than scan again.
    let ct = contact;
    let submerged = ct.water;
    let cushioned = ct.cobweb || ct.water;
    if cushioned {
        p.fall_distance = 0.0;
    }

    if submerged && p.jump_held {
        p.vel.y += c.swim_up_impulse;
    }

    let gravity = if p.vel.y <= 0.0 && p.effects.has(Effect::SlowFalling) { SLOW_FALLING_GRAVITY } else { GRAVITY_PER_TICK };
    if p.effects.has(Effect::SlowFalling) {
        p.fall_distance = 0.0;
    }
    p.gliding &= p.elytra_on && !p.on_ground && !submerged;
    p.fall_grace = p.fall_grace.saturating_sub(1);
    if p.gliding {
        glide(p, gravity);
        // Vanilla `checkFallDistanceAccumulation`: a shallow glide is no fall.
        if p.vel.y > -0.5 {
            p.fall_distance = p.fall_distance.min(1.0);
        }
    }

    let mut delta = Vec3::new(p.vel.x, p.vel.y, p.vel.z);

    // Vanilla "sneak doesn't walk off ledges": a grounded, crouching player's
    // horizontal delta is shrunk until a foot still has solid support.
    if p.sneaking && p.on_ground {
        let (mut dx, mut dz) = (delta.x, delta.z);
        collision::back_off_from_edge(p.pos, &mut dx, &mut dz, world, terrain);
        if dx != delta.x {
            p.vel.x = 0.0;
        }
        if dz != delta.z {
            p.vel.z = 0.0;
        }
        delta.x = dx;
        delta.z = dz;
    }

    let res = collision::move_with_collision(
        &mut p.pos,
        delta,
        PLAYER_HEIGHT,
        p.on_ground,
        MAX_UP_STEP,
        world,
        terrain,
        scratch,
    );

    p.on_ground = res.hit_y_neg && delta.y <= 0.0;
    if res.hit_y_neg || res.hit_y_pos {
        p.vel.y = 0.0;
    }
    if res.hit_x && !res.stepped_up {
        p.vel.x = 0.0;
    }
    if res.hit_z && !res.stepped_up {
        p.vel.z = 0.0;
    }

    // Vanilla `checkFallDamage`: accumulate the *applied* downward move, reset
    // only on landing.
    let mut lost = 0.0;
    if p.gliding && (res.hit_x || res.hit_z) {
        let before = delta.x.hypot(delta.z);
        lost = p.hurt((before - p.vel.x.hypot(p.vel.z)) * 10.0 - 3.0, Damage::Wall).lost;
    }
    if p.on_ground {
        if !cushioned && !submerged && p.fall_distance > 0.0 {
            p.pending_falls.push((half_trip_ticks(p.delay_ms), p.fall_distance, p.pos.y));
        }
        p.fall_distance = 0.0;
    } else if res.applied.y < 0.0 {
        p.fall_distance -= res.applied.y;
    }

    if submerged {
        // Vanilla water physics: buoyant fall and ~0.8 drag on every axis.
        p.vel.x *= c.swim_drag;
        p.vel.z *= c.swim_drag;
        p.vel.y = (p.vel.y - c.swim_gravity) * c.swim_drag;
    } else if !p.gliding {
        p.vel.y = ((p.vel.y - gravity) * Y_DRAG).max(TERMINAL_VELOCITY_PER_TICK);
        let drag = if p.ground_friction { GROUND_DRAG } else { AIR_DRAG };
        p.vel.x *= drag;
        p.vel.z *= drag;
    }

    // Circular platform rim: hard clamp, then de-penetrate in case the clamp
    // shoved the player into a block near the edge.
    let r = (p.pos.x * p.pos.x + p.pos.z * p.pos.z).sqrt();
    let arena_radius = cfg().arena_radius;
    if r > arena_radius {
        let scale = arena_radius / r;
        p.pos.x *= scale;
        p.pos.z *= scale;
        p.vel.x = 0.0;
        p.vel.z = 0.0;
        collision::push_out_of_solids(&mut p.pos, &mut p.vel, PLAYER_HEIGHT, world, terrain);
    }

    // Sprinting costs hunger by the distance actually covered (vanilla
    // 0.1 exhaustion/block). `dist_moved_last_tick` feeds the sweep check.
    p.last_move = Vec3::new(p.pos.x - prev.x, p.pos.y - prev.y, p.pos.z - prev.z);
    let moved = p.last_move.horizontal_length();
    p.dist_moved_last_tick = moved;
    if p.sprinting {
        add_exhaustion(p, c.sprint_exhaustion_per_block * moved);
    }

    lost
}

const SLOW_FALLING_GRAVITY: f32 = 0.01;

/// One tick of elytra flight (`LivingEntity.updateFallFlyingMovement`) and of the rocket
/// that pushes it.
fn glide(p: &mut Player, gravity: f32) {
    let look = look_direction(p.yaw, p.pitch);
    if p.rocket_ticks > 0 {
        p.rocket_ticks -= 1;
        p.vel.x += look.x * 0.1 + (look.x * 1.5 - p.vel.x) * 0.5;
        p.vel.y += look.y * 0.1 + (look.y * 1.5 - p.vel.y) * 0.5;
        p.vel.z += look.z * 0.1 + (look.z * 1.5 - p.vel.z) * 0.5;
    }
    let look_len = look.x.hypot(look.z).max(1e-4);
    let (dir_x, dir_z) = (look.x / look_len, look.z / look_len);
    let speed = p.vel.x.hypot(p.vel.z);
    let lift = p.pitch.cos().powi(2);
    p.vel.y += gravity * (-1.0 + lift * 0.75);
    if p.vel.y < 0.0 {
        let convert = p.vel.y * -0.1 * lift;
        p.vel.x += dir_x * convert;
        p.vel.y += convert;
        p.vel.z += dir_z * convert;
    }
    if p.pitch < 0.0 {
        let convert = speed * -p.pitch.sin() * 0.04;
        p.vel.x -= dir_x * convert;
        p.vel.y += convert * 3.2;
        p.vel.z -= dir_z * convert;
    }
    p.vel.x += (dir_x * speed - p.vel.x) * 0.1;
    p.vel.z += (dir_z * speed - p.vel.z) * 0.1;
    p.vel.x *= 0.99;
    p.vel.y *= 0.98;
    p.vel.z *= 0.99;
}

/// Cobweb slow / lava & burn damage / water fire-out, the golden-apple Regen
/// tick, and vanilla hunger-gated natural regen (or starvation at food 0).
/// Returns HP lost this tick.
pub(crate) fn apply_block_effects(p: &mut Player, world: &BlockWorld, terrain: &Terrain) -> f32 {
    let c = &cfg().combat;
    let ct = world.player_contact(p.pos);
    let (in_cobweb, in_water, in_lava) = (ct.cobweb, ct.water, ct.lava);

    // Vanilla flowing-fluid push: every fluid cell the hitbox overlaps adds a
    // shove toward its lower-level neighbours; the sum is normalized and
    // scaled (water 0.014 / lava 0.007 per tick).
    if in_water || in_lava {
        let push = world.flow_push(p.pos, terrain);
        let mag = (push.x * push.x + push.z * push.z).sqrt();
        if mag > 1e-6 {
            let scale = if in_water { c.water_push_per_tick } else { c.lava_push_per_tick } / mag;
            p.vel.x += push.x * scale;
            p.vel.z += push.z * scale;
        }
    }

    if in_cobweb {
        p.vel.x *= c.cobweb_velocity_multiplier;
        p.vel.z *= c.cobweb_velocity_multiplier;
        // Vanilla crushes vertical harder than horizontal in a web.
        p.vel.y *= c.cobweb_fall_multiplier;
        p.fall_distance = 0.0;
    }
    if in_water {
        // Horizontal / vertical water drag + buoyancy is handled in
        // `integrate` (swim physics); here we just kill fire.
        p.burn_time_left = 0.0;
        p.burn_accum = 0.0;
        p.fall_distance = 0.0;
    }
    // Fire Resistance: no burn is set and no fire/lava damage lands (the
    // lava velocity slow is physical, so it still applies).
    let fire_immune = p.effects.fire_immune();
    if in_lava {
        if !fire_immune {
            p.burn_time_left = c.lava_burn_seconds;
        }
        p.vel.x *= 0.5;
        p.vel.z *= 0.5;
    }

    // Lava tries to hurt every tick, and the hurt timer spaces it out; fire once a second.
    let mut lost = 0.0;
    if in_lava {
        lost += p.hurt(c.lava_damage, Damage::Lava).lost;
    }
    if p.burn_time_left > 0.0 {
        p.burn_time_left = (p.burn_time_left - DT).max(0.0);
        p.burn_accum += c.lava_burn_rate * DT;
        if p.burn_accum >= 1.0 - 1e-4 {
            p.burn_accum = 0.0;
            lost += p.hurt(1.0, Damage::Burn).lost;
        }
    }
    if p.absorption_time_left > 0.0 {
        p.absorption_time_left -= DT;
        if p.absorption_time_left <= 0.0 {
            p.absorption = 0.0;
        }
    }

    // Regeneration (golden apple / head). It doesn't add to a totem's.
    if p.regen_time_left > 0.0 {
        p.regen_time_left -= DT;
        if !p.effects.has(Effect::Regeneration) {
            p.heal(p.regen_rate * DT);
        }
        if p.regen_time_left <= 0.0 {
            p.regen_rate = 0.0;
        }
    }

    // Potion effects: tick timers; Regeneration heals, Poison chips away
    // (bypasses armour and i-frames, but never reduces below 1 HP).
    let (potion_heal, potion_poison) = p.effects.tick();
    if potion_heal > 0.0 {
        p.heal(potion_heal);
    }
    if potion_poison > 0.0 && p.hp > 1.0 {
        let d = potion_poison.min(p.hp - 1.0);
        p.hp -= d;
        lost += d;
    }

    // Vanilla hunger-based natural regen: when the `naturalRegeneration`
    // gamerule is on and the player is well-fed, heal 1 HP at a time - fast
    // while saturation remains, slowly on food alone - each HP spending
    // `regen_exhaustion`. At food 0, starve for 1 HP instead.
    if p.hp > 0.0 {
        if p.food <= 0.0 {
            p.starve_accum += DT / c.starve_damage_seconds.max(1e-3);
            if p.starve_accum >= 1.0 {
                p.starve_accum -= 1.0;
                lost += p.hurt(1.0, Damage::Starve).lost;
            }
        } else if cfg().natural_regen && p.hp < combat::MAX_HP && p.food >= c.min_food_to_regen {
            let per_hp = if p.saturation > 0.0 {
                c.saturated_regen_seconds
            } else {
                c.unsaturated_regen_seconds
            };
            p.regen_accum += DT / per_hp.max(1e-3);
            if p.regen_accum >= 1.0 {
                p.regen_accum -= 1.0;
                p.heal(1.0);
                add_exhaustion(p, c.regen_exhaustion);
            }
        }
    }
    p.time_since_damage += DT;

    lost
}

/// Vanilla's soft push between overlapping players (`Entity.push`): a small
/// velocity away from each other, so they can run through one another.
pub(crate) fn push_apart(a: &mut Player, b: &mut Player) {
    if !aabb_overlap(&Aabb::player_box(a.pos, a.hitbox_height()), &Aabb::player_box(b.pos, b.hitbox_height())) {
        return;
    }
    let (dx, dz) = (b.pos.x - a.pos.x, b.pos.z - a.pos.z);
    let longest = dx.abs().max(dz.abs());
    if longest < 0.01 {
        return;
    }
    let scale = PLAYER_PUSH / longest.sqrt() * (1.0 / longest.sqrt()).min(1.0);
    a.vel.x -= dx * scale;
    a.vel.z -= dz * scale;
    b.vel.x += dx * scale;
    b.vel.z += dz * scale;
}

impl Player {
    /// One tick of the way for knockback; what arrives replaces the velocity.
    pub(crate) fn receive_knockback(&mut self) {
        let vel = &mut self.vel;
        let knocked = &mut self.knocked;
        *knocked = false;
        let on_ground = self.on_ground;
        self.incoming_knockback.retain_mut(|(ticks_left, new_vel)| {
            if *ticks_left == 0 {
                *vel = *new_vel;
                *knocked = on_ground;
                return false;
            }
            *ticks_left -= 1;
            true
        });
        self.incoming_push.retain_mut(|(ticks_left, push)| {
            if *ticks_left == 0 {
                *vel = Vec3::new(vel.x + push.x, vel.y + push.y, vel.z + push.z);
                return false;
            }
            *ticks_left -= 1;
            true
        });
    }

    /// Roll this tick's latency: jitter around the match's baseline, and a lag
    /// spike starting with `spike` = (extra ms, ticks). Latency only rises by the
    /// time that passes, so a spike freezes what this player sees and then lets
    /// them catch up, rather than sending everybody back in time.
    pub(crate) fn roll_latency(&mut self, jitter: f32, spike: Option<(f32, u32)>) {
        self.ping_ms = (self.base_ping_ms + jitter).clamp(cfg().min_ping_ms, cfg().max_ping_ms);
        if let Some((ms, ticks)) = spike {
            self.spike_ms = ms;
            self.spike_ticks = ticks;
        }
        let extra = if self.spike_ticks > 0 { self.spike_ms } else { 0.0 };
        self.spike_ticks = self.spike_ticks.saturating_sub(1);
        self.delay_ms = (self.ping_ms + extra).min(self.delay_ms + 1000.0 * DT);
    }

    /// Vanilla `getKnownSpeed`: how far the player really moved last tick.
    pub(crate) fn move_speed(&self) -> Vec3 {
        self.last_move
    }

    /// How fast others see this player go. A server doesn't send it, so both live
    /// clients work it out from how far the player moved since the last tick.
    fn seen_velocity(&self) -> Vec3 {
        let Some(last) = self.history.back() else { return Vec3::ZERO };
        let drag = if self.on_ground { GROUND_DRAG } else { AIR_DRAG };
        let vel_y = if self.on_ground { 0.0 } else { self.pos.y - last.pos.y };
        Vec3::new((self.pos.x - last.pos.x) * drag, vel_y, (self.pos.z - last.pos.z) * drag)
    }

    /// Vertical speed as the policy sees it: that of the last move (0 on the
    /// ground), where `vel.y` already has gravity for the next one. Both live
    /// clients convert theirs the same way.
    pub(crate) fn observed_vel_y(&self) -> f32 {
        if self.on_ground { 0.0 } else { self.vel.y / Y_DRAG + GRAVITY_PER_TICK }
    }

    /// This tick's public state, for another player's (possibly stale) view.
    pub(crate) fn snapshot(&self) -> PublicSnapshot {
        PublicSnapshot {
            pos: self.pos,
            vel: self.seen_velocity(),
            height: self.hitbox_height(),
            hp: self.hp,
            hurt: self.hurt_fraction(),
            absorption: self.absorption,
            shield: if self.shield_up() { 1.0 } else { self.shield_fraction() },
            eating: if self.eating() { 1.0 } else { 0.0 },
            sneaking: if self.sneaking { 1.0 } else { 0.0 },
            held: self.held,
            offhand: self.offhand,
            gliding: self.gliding,
        }
    }

    /// Append this tick's snapshot, trimming the ring to `MAX_DELAY_TICKS + 1`.
    pub(crate) fn push_snapshot(&mut self) {
        self.history.push_back(self.snapshot());
        while self.history.len() > MAX_DELAY_TICKS + 1 {
            self.history.pop_front();
        }
    }

    /// This player as seen by an observer whose latency is `observer_ms`: a move
    /// takes half of this player's ping to reach the server and half of the
    /// observer's to get to them. Falls back to the live snapshot before the
    /// ring has filled.
    pub(crate) fn delayed_view(&self, observer_ms: f32) -> PublicSnapshot {
        self.view_from(0.5 * (self.delay_ms + observer_ms))
    }

    /// What this player's own client knows of what the server decides (hp, hurt).
    pub(crate) fn own_view(&self) -> PublicSnapshot {
        self.view_from(0.5 * self.delay_ms)
    }

    fn view_from(&self, age_ms: f32) -> PublicSnapshot {
        if self.history.is_empty() {
            return self.snapshot();
        }
        let back = delay_back(self.history.len(), age_ms);
        self.history[self.history.len() - 1 - back]
    }

    /// The hitbox an attacker with `observer_ms` of latency raycasts against:
    /// vanilla melee hit detection is client-side, so the swing tests against
    /// where the target is on the attacker's screen, not on the server.
    pub(crate) fn delayed_hitbox(&self, observer_ms: f32) -> Aabb {
        let s = self.delayed_view(observer_ms);
        Aabb::player_box(s.pos, s.height)
    }
}
