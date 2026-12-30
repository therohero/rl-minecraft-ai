//! Derived game state the 26.4.1 protocol doesn't hand a client as one
//! ready-made field, reconstructed here from packets and from the bot's own
//! inputs so `build_observation` can fill what the sim trained against
//! instead of a hardcoded neutral.
//!
//! Two sources:
//!   * **packets** (`on_packet`, fed from `Event::Packet`): scoreboard team
//!     membership (`ClientboundSetPlayerTeam`), other players' main-hand item
//!     (`ClientboundSetEquipment`), everybody's hurt flash
//!     (`ClientboundHurtAnimation` / `ClientboundDamageEvent`) and shield
//!     lock-out (`ClientboundCooldown` naming the shield item);
//!   * **the bot's own actions** (`note_bow_draw`, `note_hotbar_swap`): the
//!     draw timer and the modern-input-order swap lock-out are things the bot
//!     *does*, so it simply counts the ticks.
//!
//! All timers are in game ticks and advanced once per tick by `advance`.

use std::collections::{HashMap, HashSet, VecDeque};

use azalea::Vec3;
use azalea::registry::item::components::EquipmentSlot;
use azalea::protocol::packets::game::ClientboundGamePacket;
use azalea::protocol::packets::game::c_set_player_team::Method as TeamMethod;
use azalea::registry::builtin::ItemKind;
use azalea::core::entity_id::MinecraftEntityId;

/// Sim's `hurt_time_left` is the 20-tick (1.0 s) `invulnerableTime` window,
/// not vanilla's shorter 10-tick `hurtTime` render timer - match the sim.
const HURT_WINDOW_TICKS: u32 = 20;

/// How many ticks back another player's speed is measured over. Servers send
/// player positions every 2 ticks, so a 1-tick difference would alternate
/// between zero and double the real speed.
const SPEED_WINDOW_TICKS: usize = 2;
/// A jump longer than this per tick is a teleport, not movement.
const TELEPORT_BLOCKS_PER_TICK: f64 = 4.0;

/// Whether another player counts as friend or foe for the observation split
/// and the attack guard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation {
    Teammate,
    Enemy,
}

#[derive(Default)]
pub struct Tracker {
    /// scoreboard team name -> member entry names (player names for players).
    teams: HashMap<String, HashSet<String>>,
    /// The team this bot's own name is on, if any.
    my_team: Option<String>,
    /// Other entities' main-hand item, from `ClientboundSetEquipment`.
    mainhand: HashMap<MinecraftEntityId, ItemKind>,
    offhand: HashMap<MinecraftEntityId, ItemKind>,
    /// Our own item cooldowns by group: `(ticks left, ticks in total)`.
    cooldowns: HashMap<String, (u32, u32)>,
    /// Other players' last few per-tick positions, oldest first.
    positions: HashMap<MinecraftEntityId, VecDeque<Vec3>>,
    /// Ticks left on our hurt-invulnerability flash (counts down).
    hurt_ticks: u32,
    /// The same for every other entity that was hurt lately.
    others_hurt_ticks: HashMap<MinecraftEntityId, u32>,
    /// Ticks left on a shield lock-out from an axe hit (counts down).
    shield_disabled_ticks: u32,
    /// Ticks we've been holding right-click with a bow in hand (counts up).
    bow_draw_ticks: u32,
    /// Ticks left on the post-swap attack/use lock-out (`--input-order
    /// modern`; counts down).
    swap_lockout_ticks: u32,
}

impl Tracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one packet. `my_name` / `my_id` identify this bot so its own
    /// team membership and hurt animation are recognised; `my_id` is `None`
    /// until the bot has spawned.
    pub fn on_packet(
        &mut self,
        packet: &ClientboundGamePacket,
        my_name: &str,
        my_id: Option<MinecraftEntityId>,
    ) {
        match packet {
            ClientboundGamePacket::SetPlayerTeam(p) => {
                self.apply_team(&p.name, &p.method);
                self.recompute_my_team(my_name);
            }
            ClientboundGamePacket::SetEquipment(p) => {
                for (slot, stack) in &p.slots.slots {
                    let hand = match slot {
                        EquipmentSlot::Mainhand => &mut self.mainhand,
                        EquipmentSlot::Offhand => &mut self.offhand,
                        _ => continue,
                    };
                    if stack.is_present() {
                        hand.insert(p.entity_id, stack.kind());
                    } else {
                        hand.remove(&p.entity_id);
                    }
                }
            }
            ClientboundGamePacket::HurtAnimation(p) if my_id == Some(p.id) => {
                self.hurt_ticks = HURT_WINDOW_TICKS;
            }
            ClientboundGamePacket::DamageEvent(p) if my_id == Some(p.entity_id) => {
                self.hurt_ticks = HURT_WINDOW_TICKS;
            }
            ClientboundGamePacket::DamageEvent(p) => {
                self.others_hurt_ticks.insert(p.entity_id, HURT_WINDOW_TICKS);
            }
            ClientboundGamePacket::Cooldown(p) => {
                let group = p.cooldown_group.to_string();
                if group == "minecraft:shield" {
                    self.shield_disabled_ticks = p.duration;
                } else {
                    self.cooldowns.insert(group, (p.duration, p.duration.max(1)));
                }
            }
            _ => {}
        }
    }

    fn apply_team(&mut self, name: &str, method: &TeamMethod) {
        match method {
            TeamMethod::Add((_, players)) => {
                self.teams
                    .insert(name.to_owned(), players.iter().cloned().collect());
            }
            TeamMethod::Remove => {
                self.teams.remove(name);
            }
            TeamMethod::Join(players) => {
                self.teams
                    .entry(name.to_owned())
                    .or_default()
                    .extend(players.iter().cloned());
            }
            TeamMethod::Leave(players) => {
                if let Some(members) = self.teams.get_mut(name) {
                    for p in players {
                        members.remove(p);
                    }
                }
            }
            TeamMethod::Change(_) => {}
        }
    }

    fn recompute_my_team(&mut self, my_name: &str) {
        self.my_team = self
            .teams
            .iter()
            .find(|(_, members)| members.contains(my_name))
            .map(|(name, _)| name.clone());
    }

    /// Friend or foe for `player_name`. With no scoreboard teams in play
    /// (the common case), everyone is an enemy - the pre-team behaviour.
    pub fn relation(&self, player_name: &str) -> Relation {
        match &self.my_team {
            Some(team) if self
                .teams
                .get(team)
                .is_some_and(|m| m.contains(player_name)) =>
            {
                Relation::Teammate
            }
            _ => Relation::Enemy,
        }
    }

    /// The main-hand item last broadcast for `id`, if any.
    pub fn mainhand_of(&self, id: MinecraftEntityId) -> Option<ItemKind> {
        self.mainhand.get(&id).copied()
    }

    pub fn offhand_of(&self, id: MinecraftEntityId) -> Option<ItemKind> {
        self.offhand.get(&id).copied()
    }

    /// The part of an item group's cooldown that is left, 0 once it can be used.
    pub fn cooldown_left(&self, group: &str) -> f64 {
        self.cooldowns.get(group).map_or(0.0, |&(left, total)| left as f64 / total as f64)
    }

    /// Record where every visible player is this tick (players no longer
    /// listed are forgotten). Call exactly once per tick.
    pub fn track_positions(&mut self, players: impl Iterator<Item = (MinecraftEntityId, Vec3)>) {
        let mut old = std::mem::take(&mut self.positions);
        for (id, pos) in players {
            let mut trail = old.remove(&id).unwrap_or_default();
            trail.push_back(pos);
            if trail.len() > SPEED_WINDOW_TICKS + 1 {
                trail.pop_front();
            }
            self.positions.insert(id, trail);
        }
    }

    /// Blocks per tick `id` has been moving, from its tracked positions. The
    /// protocol only sends another player's velocity on knockback, so the
    /// entity's own velocity field doesn't show walking or strafing.
    pub fn movement_of(&self, id: MinecraftEntityId) -> Vec3 {
        let Some(trail) = self.positions.get(&id) else { return Vec3::ZERO };
        let (Some(first), Some(last)) = (trail.front(), trail.back()) else { return Vec3::ZERO };
        let ticks = (trail.len() - 1).max(1) as f64;
        let d = Vec3::new(
            (last.x - first.x) / ticks,
            (last.y - first.y) / ticks,
            (last.z - first.z) / ticks,
        );
        if d.x * d.x + d.y * d.y + d.z * d.z > TELEPORT_BLOCKS_PER_TICK.powi(2) {
            return Vec3::ZERO;
        }
        d
    }

    /// Advance every tick timer by one tick. `drawing_bow` is whether the
    /// bot is holding right-click with a bow in hand *this* tick.
    pub fn advance(&mut self, drawing_bow: bool) {
        self.hurt_ticks = self.hurt_ticks.saturating_sub(1);
        self.others_hurt_ticks.retain(|_, ticks| {
            *ticks -= 1;
            *ticks > 0
        });
        self.shield_disabled_ticks = self.shield_disabled_ticks.saturating_sub(1);
        self.cooldowns.retain(|_, (left, _)| {
            *left = left.saturating_sub(1);
            *left > 0
        });
        self.swap_lockout_ticks = self.swap_lockout_ticks.saturating_sub(1);
        self.bow_draw_ticks = if drawing_bow {
            self.bow_draw_ticks.saturating_add(1)
        } else {
            0
        };
    }

    /// Record a hotbar swap the bot just performed, starting the modern
    /// input-order lock-out (`lockout_ticks == 0` for the legacy order).
    pub fn note_hotbar_swap(&mut self, lockout_ticks: u32) {
        self.swap_lockout_ticks = self.swap_lockout_ticks.max(lockout_ticks);
    }

    // --- normalised observation fields (mirroring sim/src/observation.rs) ---

    /// `hurt_time_left / hurt_invulnerability_seconds`.
    pub fn self_hurt(&self, hurt_window_seconds: f64) -> f64 {
        hurt_fraction(self.hurt_ticks, hurt_window_seconds)
    }

    /// The same for another entity.
    pub fn hurt_of(&self, id: MinecraftEntityId, hurt_window_seconds: f64) -> f64 {
        hurt_fraction(self.others_hurt_ticks.get(&id).copied().unwrap_or(0), hurt_window_seconds)
    }

    /// `shield_disabled_time / axe_shield_disable_seconds`.
    pub fn self_shield_disabled(&self, disable_seconds: f64) -> f64 {
        if disable_seconds <= 0.0 {
            return 0.0;
        }
        let ticks = (disable_seconds / 0.05).max(1.0);
        (self.shield_disabled_ticks as f64 / ticks).clamp(0.0, 1.0)
    }

    /// `bow_draw / bow_max_draw_seconds`.
    pub fn self_bow_draw(&self, max_draw_seconds: f64) -> f64 {
        if max_draw_seconds <= 0.0 {
            return 0.0;
        }
        (self.bow_draw_ticks as f64 * 0.05 / max_draw_seconds).clamp(0.0, 1.0)
    }

    /// `swap_lockout / swap_lockout_seconds`.
    pub fn self_swap_lockout(&self, lockout_seconds: f64) -> f64 {
        let ticks = (lockout_seconds / 0.05).max(1.0);
        (self.swap_lockout_ticks as f64 / ticks).clamp(0.0, 1.0)
    }
}

fn hurt_fraction(ticks_left: u32, window_seconds: f64) -> f64 {
    if window_seconds <= 0.0 {
        return 0.0;
    }
    let window_ticks = (window_seconds / 0.05).max(1.0);
    (ticks_left as f64 / window_ticks).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cooldown_runs_out() {
        let mut t = Tracker::new();
        t.cooldowns.insert("minecraft:ender_pearl".to_string(), (2, 2));
        assert_eq!(t.cooldown_left("minecraft:ender_pearl"), 1.0);
        t.advance(false);
        assert_eq!(t.cooldown_left("minecraft:ender_pearl"), 0.5);
        t.advance(false);
        assert_eq!(t.cooldown_left("minecraft:ender_pearl"), 0.0);
    }

    #[test]
    fn no_teams_means_everyone_is_an_enemy() {
        let t = Tracker::new();
        assert_eq!(t.relation("SomePlayer"), Relation::Enemy);
    }

    #[test]
    fn team_membership_splits_friend_from_foe() {
        let mut t = Tracker::new();
        let mut red = HashSet::new();
        red.insert("Bot".to_string());
        red.insert("Ally".to_string());
        t.teams.insert("red".to_string(), red);
        let mut blue = HashSet::new();
        blue.insert("Foe".to_string());
        t.teams.insert("blue".to_string(), blue);
        t.recompute_my_team("Bot");

        assert_eq!(t.relation("Ally"), Relation::Teammate);
        assert_eq!(t.relation("Foe"), Relation::Enemy);
        assert_eq!(t.relation("Stranger"), Relation::Enemy);
    }

    #[test]
    fn leaving_a_team_drops_the_membership() {
        let mut t = Tracker::new();
        t.apply_team(
            "red",
            &TeamMethod::Join(vec!["Bot".to_string(), "Ally".to_string()]),
        );
        t.recompute_my_team("Bot");
        assert_eq!(t.relation("Ally"), Relation::Teammate);

        t.apply_team("red", &TeamMethod::Leave(vec!["Ally".to_string()]));
        assert_eq!(t.relation("Ally"), Relation::Enemy);
    }

    #[test]
    fn hurt_timer_ramps_then_decays() {
        let mut t = Tracker::new();
        assert_eq!(t.self_hurt(1.0), 0.0);
        t.hurt_ticks = HURT_WINDOW_TICKS;
        assert!((t.self_hurt(1.0) - 1.0).abs() < 1e-9);
        for _ in 0..10 {
            t.advance(false);
        }
        assert!((t.self_hurt(1.0) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn another_players_hurt_timer_is_their_own() {
        let (hit, other) = (MinecraftEntityId(7), MinecraftEntityId(8));
        let mut t = Tracker::new();
        t.others_hurt_ticks.insert(hit, HURT_WINDOW_TICKS);
        for _ in 0..10 {
            t.advance(false);
        }
        assert!((t.hurt_of(hit, 1.0) - 0.5).abs() < 1e-9);
        assert_eq!((t.hurt_of(other, 1.0), t.self_hurt(1.0)), (0.0, 0.0));
        for _ in 0..10 {
            t.advance(false);
        }
        assert!(t.others_hurt_ticks.is_empty(), "forgotten once it ran out");
    }

    #[test]
    fn bow_draw_counts_up_while_drawing_and_resets_when_released() {
        let mut t = Tracker::new();
        for _ in 0..10 {
            t.advance(true);
        }
        // 10 ticks * 0.05 s / 1.0 s max draw
        assert!((t.self_bow_draw(1.0) - 0.5).abs() < 1e-9);
        t.advance(false);
        assert_eq!(t.self_bow_draw(1.0), 0.0);
    }

    #[test]
    fn swap_lockout_is_zero_under_the_legacy_input_order() {
        let mut t = Tracker::new();
        t.note_hotbar_swap(0);
        assert_eq!(t.self_swap_lockout(0.05), 0.0);
        t.note_hotbar_swap(1);
        assert!(t.self_swap_lockout(0.05) > 0.0);
        t.advance(false);
        assert_eq!(t.self_swap_lockout(0.05), 0.0);
    }

    #[test]
    fn speed_is_steady_when_positions_arrive_every_other_tick() {
        let id = MinecraftEntityId(7);
        let mut t = Tracker::new();
        for (tick, x) in [0.0, 0.0, 0.4, 0.4, 0.8, 0.8].into_iter().enumerate() {
            t.track_positions([(id, Vec3::new(x, 64.0, 0.0))].into_iter());
            if tick >= 2 {
                assert!((t.movement_of(id).x - 0.2).abs() < 1e-9, "tick {tick}");
            }
        }
        t.track_positions([(id, Vec3::new(500.0, 64.0, 0.0))].into_iter());
        assert_eq!(t.movement_of(id).x, 0.0, "a teleport is not speed");
        t.track_positions(std::iter::empty());
        assert_eq!(t.movement_of(id).x, 0.0, "an unseen player is forgotten");
    }
}
