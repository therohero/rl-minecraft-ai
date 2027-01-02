use azalea_core::{game_type::GameMode, tick::GameTick};
use azalea_entity::{
    Attributes, Physics, indexing::EntityIdIndex, inventory::Inventory, metadata::Sprinting,
    update_bounding_box,
};
use azalea_physics::PhysicsSystems;
use azalea_protocol::packets::game::ServerboundAttack;
use azalea_registry::builtin::ItemKind;
use bevy_app::{App, Plugin, Update};
use bevy_ecs::prelude::*;
use derive_more::{Deref, DerefMut};
use tracing::warn;

use super::packet::game::SendGamePacketEvent;
use crate::{interact::SwingArmEvent, movement::MoveEventsSystems, respawn::perform_respawn};

pub struct AttackPlugin;
impl Plugin for AttackPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<AttackEvent>()
            .add_systems(
                Update,
                handle_attack_event
                    .before(update_bounding_box)
                    .before(MoveEventsSystems)
                    .after(perform_respawn),
            )
            .add_systems(
                GameTick,
                (
                    // in vanilla, handle_attack_queued is part of
                    // `handleKeybinds`
                    // rl-minecraft-ai patch: so it runs before the player moves.
                    // Upstream ran it after, and the slowdown of a sprint hit came
                    // one tick late.
                    handle_attack_queued
                        .before(PhysicsSystems)
                        .before(super::movement::update_pose)
                        .before(super::tick_end::game_tick_packet),
                    increment_ticks_since_last_attack,
                    update_attack_strength_scale.after(PhysicsSystems),
                )
                    .chain(),
            );
    }
}

/// A component that indicates that this client will be attacking the given
/// entity next tick.
#[derive(Clone, Component, Debug)]
pub struct AttackQueued {
    pub target: Entity,
}
#[allow(clippy::type_complexity)]
pub fn handle_attack_queued(
    mut commands: Commands,
    mut query: Query<(
        Entity,
        &mut TicksSinceLastAttack,
        &mut Physics,
        &Sprinting,
        &AttackStrengthScale,
        &AttackQueued,
        &GameMode,
        &EntityIdIndex,
    )>,
) {
    for (
        client_entity,
        mut ticks_since_last_attack,
        mut physics,
        sprinting,
        attack_strength_scale,
        attack_queued,
        &game_mode,
        entity_id_index,
    ) in &mut query
    {
        let target_entity = attack_queued.target;

        // Remove AttackQueued unconditionally, before the EntityIdIndex
        // lookup below can bail out via `continue`.
        commands.entity(client_entity).remove::<AttackQueued>();

        let Some(target_entity_id) = entity_id_index.get_by_ecs_entity(target_entity) else {
            warn!("tried to attack entity {target_entity} which isn't in our EntityIdIndex");
            continue;
        };

        commands.trigger(SendGamePacketEvent::new(
            client_entity,
            ServerboundAttack {
                entity_id: target_entity_id,
            },
        ));
        commands.trigger(SwingArmEvent {
            entity: client_entity,
        });

        // we can't attack if we're in spectator mode but it still sends the
        // attack packet
        if game_mode == GameMode::Spectator {
            continue;
        };

        ticks_since_last_attack.0 = 0;

        // rl-minecraft-ai patch: only a charged sprint hit slows the attacker, and
        // `Sprinting` stays set. Vanilla also clears it, but holding the key sets
        // it again before `send_sprinting_if_needed`, so the server is never told
        // and the next sprint hit needs a W-tap. Clearing it here sent a stop and
        // a start by itself after every hit.
        if **sprinting && **attack_strength_scale > 0.9 {
            physics.velocity = physics.velocity.multiply(0.6, 1.0, 0.6);
        }
    }
}

/// Queues up an attack packet for next tick by inserting the [`AttackQueued`]
/// component to our client.
#[derive(Message)]
pub struct AttackEvent {
    /// Our client entity that will send the packets to attack.
    pub entity: Entity,
    /// The entity that will be attacked.
    pub target: Entity,
}
pub fn handle_attack_event(mut events: MessageReader<AttackEvent>, mut commands: Commands) {
    for event in events.read() {
        commands.entity(event.entity).insert(AttackQueued {
            target: event.target,
        });
    }
}

#[derive(Bundle, Default)]
pub struct AttackBundle {
    pub ticks_since_last_attack: TicksSinceLastAttack,
    pub attack_strength_scale: AttackStrengthScale,
    pub last_main_hand: LastMainHand,
}

#[derive(Clone, Component, Default, Deref, DerefMut)]
pub struct TicksSinceLastAttack(pub u32);

/// rl-minecraft-ai patch: what the main hand held last tick.
#[derive(Clone, Component, Default)]
pub struct LastMainHand(Option<ItemKind>);

/// rl-minecraft-ai patch: another item in the main hand also starts the charge
/// again, as in vanilla's `Player.tick`. Upstream leaves it, so the bot saw a
/// full charge after taking its sword back and hit for almost nothing.
pub fn increment_ticks_since_last_attack(
    mut query: Query<(&mut TicksSinceLastAttack, &mut LastMainHand, &Inventory)>,
) {
    for (mut ticks_since_last_attack, mut last_main_hand, inventory) in query.iter_mut() {
        **ticks_since_last_attack += 1;
        let held = inventory.held_item().kind();
        if last_main_hand.0.replace(held).is_some_and(|last| last != held) {
            **ticks_since_last_attack = 0;
        }
    }
}

#[derive(Clone, Component, Default, Deref, DerefMut)]
pub struct AttackStrengthScale(pub f32);
pub fn update_attack_strength_scale(
    mut query: Query<(&TicksSinceLastAttack, &Attributes, &mut AttackStrengthScale)>,
) {
    for (ticks_since_last_attack, attributes, mut attack_strength_scale) in query.iter_mut() {
        // look 0.5 ticks into the future because that's what vanilla does
        **attack_strength_scale =
            get_attack_strength_scale(ticks_since_last_attack.0, attributes, 0.5);
    }
}

/// Returns how long it takes for the attack cooldown to reset (in ticks).
pub fn get_attack_strength_delay(attributes: &Attributes) -> f32 {
    ((1. / attributes.attack_speed.calculate()) * 20.) as f32
}

pub fn get_attack_strength_scale(
    ticks_since_last_attack: u32,
    attributes: &Attributes,
    in_ticks: f32,
) -> f32 {
    let attack_strength_delay = get_attack_strength_delay(attributes);
    let attack_strength = (ticks_since_last_attack as f32 + in_ticks) / attack_strength_delay;
    attack_strength.clamp(0., 1.)
}
