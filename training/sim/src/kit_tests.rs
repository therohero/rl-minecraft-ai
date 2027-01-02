//! The items and rules of the MCTiers kits, played through whole arena ticks.

use super::*;
use crate::combat::{Damage, MAX_HP};
use crate::config::Kit;
use crate::effects::Effect;
use crate::kit::{HOTBAR_ACTION_DIM, HOTBAR_SLOTS, SWAP_HANDS_ACTION};
use crate::player::FULLY_CHARGED;
use std::f32::consts::{FRAC_PI_2, PI};

const NOOP: Action = Action::NOOP;
const DOWN: f32 = FRAC_PI_2 - 0.01;

/// Two players of `kit` on flat ground, `distance` apart along +z, facing each other.
fn fight(kit: Kit, distance: f32) -> Arena {
    let mut a = Arena::new(7);
    a.terrain = Terrain::flat();
    a.time_left = 1000.0;
    let l = loadout(kit);
    a.players[0].respawn(Vec3::new(0.5, 0.0, 0.5), 0.0, &l);
    a.players[1].respawn(Vec3::new(0.5, 0.0, 0.5 + distance), PI, &l);
    for p in &mut a.players {
        p.base_ping_ms = cfg().min_ping_ms;
        p.delay_ms = cfg().min_ping_ms;
    }
    a
}

/// Hold `item` as if it had been in hand for a while.
fn hold(p: &mut Player, item: Item) {
    p.hotbar[p.slot] = item;
    p.held = item;
    p.prev_held = item;
    p.time_since_last_attack = FULLY_CHARGED;
}

/// The hotbar action that keeps player `i`'s slot.
fn keep(a: &Arena, i: usize) -> Action {
    Action { slot: a.players[i].slot, ..NOOP }
}

fn step0(a: &mut Arena, act: Action) -> Vec<Observation> {
    let (mine, other) = (Action { slot: a.players[0].slot, ..act }, keep(a, 1));
    a.step(&[mine, other])
}

fn click_use(a: &mut Arena) -> Vec<Observation> {
    let o = step0(a, Action { use_item: true, ..NOOP });
    a.players[0].use_released_for_test();
    o
}

fn attack(a: &mut Arena) -> Vec<Observation> {
    step0(a, Action { attack: true, ..NOOP })
}

fn put(a: &mut Arena, x: i32, y: i32, z: i32, block: Block) {
    a.world.place_block_for_test(Cell::new(x, y, z), block);
}

/// Point player 0's crosshair at `at`.
fn look_at(a: &mut Arena, at: Vec3) {
    let p = &mut a.players[0];
    let (dx, dy, dz) = (at.x - p.pos.x, at.y - p.pos.y - EYE_HEIGHT, at.z - p.pos.z);
    p.yaw = (-dx).atan2(dz);
    p.pitch = (-dy).atan2(dx.hypot(dz));
}

#[test]
fn every_kit_survives_random_play() {
    let mut rng = StdRng::seed_from_u64(1);
    for kit in Kit::ALL {
        for round in 0..6 {
            let mut a = fight(kit, 2.0 + round as f32);
            if round % 2 == 0 {
                a.terrain = Terrain::random(&mut rng);
            }
            let mut held = [NOOP; 2];
            for tick in 0..600 {
                for (i, act) in held.iter_mut().enumerate() {
                    if tick % 5 == 0 {
                        *act = Action {
                            move_x: rng.gen_range(-1.0..1.0),
                            move_z: rng.gen_range(-0.3..1.0),
                            yaw_delta: rng.gen_range(-0.2..0.2),
                            pitch_delta: rng.gen_range(-0.2..0.2),
                            jump: rng.gen(),
                            attack: rng.gen(),
                            click_air: false,
                            sprint: rng.gen(),
                            use_item: rng.gen(),
                            sneak: rng.gen_bool(0.1),
                            slot: a.players[i].slot,
                        };
                        if rng.gen_bool(0.5) {
                            act.slot = rng.gen_range(0..HOTBAR_ACTION_DIM);
                        }
                    }
                }
                for o in a.step(&held) {
                    let mut row = Vec::new();
                    o.write_wire(&mut row);
                    assert_eq!(row.len(), crate::protocol::obs_floats_per_slot(cfg()));
                    assert!(row.iter().all(|v| v.is_finite()), "{kit:?}: {row:?}");
                    assert!(row.iter().all(|v| v.abs() < 1000.0), "{kit:?}: {row:?}");
                }
                for p in &a.players {
                    assert!(p.hp <= MAX_HP && p.armor.points >= 0.0);
                    let used = p.held != Item::Empty && p.held == p.offhand;
                    assert!(!used || !p.held.stacks(), "{kit:?}: {:?} in both hands", p.held);
                }
                if a.time_left > 90.0 && a.time_left < 900.0 {
                    a.time_left = 1000.0;
                }
            }
        }
    }
}

#[test]
fn every_kits_hotbar_holds_only_items_it_has() {
    for kit in Kit::ALL {
        let l = loadout(kit);
        for item in l.hotbar.into_iter().chain([l.offhand]) {
            assert!(item == Item::Empty || l.counts[item.index()] > 0, "{kit:?} lacks {item:?}");
        }
        assert_eq!(Kit::from_name(kit.name()), Some(kit));
    }
}

#[test]
fn netherite_hits_harder_and_takes_less_knockback() {
    let l = loadout(Kit::Mace);
    let w = |item| combat::weapon_for(item, item, &l.gear);
    assert_eq!((w(Item::Sword).base_damage, w(Item::Axe).base_damage), (8.0, 10.0));
    assert_eq!((w(Item::Sword).sharpness_bonus, w(Item::Mace).base_damage), (3.0, 6.0));
    assert!((l.armor.knockback_resistance - 0.4).abs() < 1e-6);
}

/// 85 raw damage: netherite takes off 16% (its floor), 20 points of protection 80%.
#[test]
fn blast_protection_cuts_a_crystal_to_a_fifth_and_its_push_to_nothing() {
    let crystal = loadout(Kit::Vanilla).armor;
    assert!((Damage::Explosion.after_armor(85.0, &crystal) - 14.28).abs() < 0.01);
    let mace = loadout(Kit::Mace).armor;
    assert!(Damage::Explosion.after_armor(85.0, &mace) > 25.0);
    // Its boots and leggings do nothing against swords.
    assert!(Damage::Melee { breach: 0 }.after_armor(10.0, &crystal) > Damage::Melee { breach: 0 }.after_armor(10.0, &mace));

    for (kit, moves) in [(Kit::Vanilla, false), (Kit::Mace, true)] {
        let mut a = fight(kit, 5.0);
        let blast = Blast::deadly(Vec3::new(0.5, 0.0, 3.5), CRYSTAL_RADIUS, 1);
        let mut ev = vec![StepEvents::default(); 2];
        a.explode(&blast, &mut ev);
        assert!(ev[0].damage_taken > 0.0);
        assert_eq!(!a.players[0].incoming_push.is_empty(), moves, "{kit:?}");
    }
}

#[test]
fn a_crystal_needs_obsidian_and_explodes_when_hit() {
    let mut a = fight(Kit::Vanilla, 6.0);
    hold(&mut a.players[0], Item::EndCrystal);
    look_at(&mut a, Vec3::new(0.5, 0.0, 3.5));
    click_use(&mut a);
    assert!(a.crystals.is_empty(), "not on the ground");

    put(&mut a, 0, 0, 3, Block::Obsidian);
    look_at(&mut a, Vec3::new(0.5, 0.9, 3.05));
    let obs = click_use(&mut a);
    assert_eq!(a.crystals.len(), 1);
    assert_eq!(a.crystals[0].pos, Vec3::new(0.5, 1.0, 3.5));
    assert_eq!(a.players[0].counts[Item::EndCrystal.index()], 127);
    if cfg().max_observed_crystals > 0 {
        assert!(obs[0].crystals[0].present);
    }
    click_use(&mut a);
    assert_eq!(a.crystals.len(), 1, "no room for a second one");

    look_at(&mut a, Vec3::new(0.5, 1.5, 3.5));
    let obs = attack(&mut a);
    assert!(a.crystals.is_empty());
    assert!(obs[0].damage_dealt > 0.0 && obs[0].damage_taken > 0.0);
    // The obsidian stays, and shields the ground from a crystal on top of it.
    assert!(a.world.is_solid_cell(Cell::new(0, 0, 3), &a.terrain));
    assert!(a.world.is_solid_cell(Cell::new(0, -1, 3), &a.terrain));
}

#[test]
fn a_crystal_shows_up_only_after_the_round_trip() {
    let mut a = fight(Kit::Vanilla, 6.0);
    for p in &mut a.players {
        p.base_ping_ms = 200.0;
        p.delay_ms = 200.0;
    }
    put(&mut a, 0, 0, 3, Block::Obsidian);
    hold(&mut a.players[0], Item::EndCrystal);
    look_at(&mut a, Vec3::new(0.5, 0.9, 3.05));
    click_use(&mut a);
    let mut ticks = 0;
    while !a.crystals.iter().any(|c| c.seen_by(&a.players[0])) {
        step0(&mut a, NOOP);
        ticks += 1;
        assert!(ticks < 10);
    }
    assert!((3..=5).contains(&ticks), "{ticks}");
}

#[test]
fn an_explosion_removes_other_crystals_without_setting_them_off() {
    let mut a = fight(Kit::Vanilla, 9.0);
    let base = Cell::new(0, 0, 3);
    a.crystals = vec![Crystal::on(base, 1), Crystal::on(base.offset(3, 0, 0), 2)];
    let mut ev = vec![StepEvents::default(); 2];
    a.explode(&Blast::deadly(Vec3::new(0.5, 0.0, 4.5), ANCHOR_RADIUS, 0), &mut ev);
    assert!(a.crystals.is_empty());
}

#[test]
fn an_anchor_explodes_once_charged_and_used_with_something_else() {
    let mut a = fight(Kit::Vanilla, 6.0);
    look_at(&mut a, Vec3::new(0.5, 0.0, 3.5));
    hold(&mut a.players[0], Item::RespawnAnchor);
    click_use(&mut a);
    let cell = Cell::new(0, 0, 3);
    assert_eq!(a.world.anchor_charge(cell), Some(0));

    look_at(&mut a, Vec3::new(0.5, 0.5, 3.5));
    hold(&mut a.players[0], Item::Sword);
    click_use(&mut a);
    assert_eq!(a.world.anchor_charge(cell), Some(0), "empty: nothing happens");
    hold(&mut a.players[0], Item::Glowstone);
    click_use(&mut a);
    assert_eq!(a.world.anchor_charge(cell), Some(1));
    hold(&mut a.players[0], Item::Totem);
    let obs = click_use(&mut a);
    assert_eq!(a.world.anchor_charge(cell), None);
    assert!(obs[0].damage_dealt > 0.0);
    assert!(!a.world.is_solid_cell(Cell::new(0, -1, 3), &a.terrain), "a crater");
    assert_eq!(a.world.support_y(0, 3, &a.terrain, 4) as i32, a.world.support_y(0, 3, &a.terrain, 9) as i32);
    assert!(a.world.support_y(0, 3, &a.terrain, 4) < 0.0);
    assert!(a.world.is_solid_cell(Cell::new(0, -6, 3), &a.terrain), "but not through the bottom");
}

#[test]
fn cover_takes_off_explosion_damage() {
    let damage_at = |wall: bool| {
        let mut a = fight(Kit::Vanilla, 5.0);
        if wall {
            for (x, y) in [(-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                put(&mut a, x, y, 2, Block::Obsidian);
            }
        }
        let mut ev = vec![StepEvents::default(); 2];
        a.explode(&Blast::deadly(Vec3::new(0.5, 0.0, 4.5), CRYSTAL_RADIUS, 1), &mut ev);
        ev[0].damage_taken
    };
    assert!(damage_at(true) < 0.5 * damage_at(false), "{} {}", damage_at(true), damage_at(false));
}

#[test]
fn a_totem_saves_once_and_the_next_needs_the_swap_key() {
    let mut a = fight(Kit::Vanilla, 5.0);
    let p = &mut a.players[0];
    p.hurt(500.0, Damage::Magic);
    assert_eq!((p.hp, p.absorption, p.totems_popped, p.offhand), (1.0, 8.0, 1, Item::Empty));
    assert!(p.effects.has(Effect::Regeneration) && p.effects.fire_immune());

    let totem_slot = p.hotbar.iter().position(|&i| i == Item::Totem).unwrap();
    let other = keep(&a, 1);
    a.step(&[Action { slot: totem_slot, ..NOOP }, other]);
    a.step(&[Action { slot: SWAP_HANDS_ACTION, ..NOOP }, other]);
    let p = &mut a.players[0];
    assert_eq!((p.offhand, p.held), (Item::Totem, Item::Empty));
    // One more from the inventory.
    a.step(&[Action { slot: HOTBAR_SLOTS + Item::Totem.index(), ..NOOP }, other]);
    assert_eq!(a.players[0].held, Item::Totem);

    let p = &mut a.players[0];
    p.counts[Item::Totem.index()] = 0;
    p.hurt_time_left = 0.0;
    p.hurt(500.0, Damage::Magic);
    assert!(!p.alive());
}

/// The timer compares damage before armour, as vanilla does: a crystal right after a sword
/// hit does all of its damage but the sword's.
#[test]
fn the_hurt_timer_goes_by_the_damage_before_armour() {
    let mut a = fight(Kit::Vanilla, 5.0);
    let armor = a.players[0].armor;
    let p = &mut a.players[0];
    p.hp = 20.0;
    assert!(p.hurt(11.0, Damage::Melee { breach: 0 }).full);
    let second = p.hurt(40.0, Damage::Explosion);
    assert!(second.landed && !second.full);
    assert!((second.lost - Damage::Explosion.after_armor(29.0, &armor)).abs() < 1e-4);
    assert!(!p.hurt(39.0, Damage::Explosion).landed);
}

#[test]
fn a_mace_hits_harder_the_further_it_falls_and_breaks_the_fall() {
    let hit = |fallen: f32| {
        let mut a = fight(Kit::Mace, 1.5);
        hold(&mut a.players[0], Item::Mace);
        a.players[1].armor = Default::default();
        a.players[1].hp = 20.0;
        let p = &mut a.players[0];
        p.on_ground = false;
        p.fall_distance = fallen;
        p.vel.y = -1.0;
        p.pos.y = 2.0;
        look_at(&mut a, Vec3::new(0.5, 1.0, 2.0));
        // What the hit does before health runs out: it takes a totem to survive.
        a.players[1].offhand = Item::Empty;
        a.players[1].counts[Item::Totem.index()] = 0;
        a.players[1].absorption = 1000.0;
        let dealt = attack(&mut a)[0].damage_dealt;
        (dealt, a)
    };
    // Out of a jump: 6 damage, a crit.
    assert!((hit(1.0).0 - 9.0).abs() < 0.01);
    // (6 + 4 * 2 + 2.5 * 2) * 1.5, (6 + 22 + 2 + 2.5 * 10) * 1.5
    assert!((hit(2.0).0 - 28.5).abs() < 0.01, "{}", hit(2.0).0);
    let (dealt, mut a) = hit(10.0);
    assert!((dealt - 82.5).abs() < 0.01, "{dealt}");

    // Wind Burst I throws the attacker up, and the landing costs nothing.
    let mut top = 0.0_f32;
    for _ in 0..100 {
        let o = step0(&mut a, NOOP);
        assert_eq!(o[0].damage_taken, 0.0);
        top = top.max(a.players[0].pos.y);
    }
    assert!((5.0..12.0).contains(&top), "{top}");
    assert!(a.players[0].on_ground);
}

#[test]
fn breach_ignores_armour() {
    let armor = loadout(Kit::Mace).armor;
    let with = Damage::Melee { breach: 4 }.after_armor(10.0, &armor);
    let without = Damage::Melee { breach: 0 }.after_armor(10.0, &armor);
    assert!(with > 2.0 * without, "{with} {without}");
}

#[test]
fn a_wind_charge_at_the_feet_throws_up_without_fall_damage() {
    let mut a = fight(Kit::Mace, 8.0);
    hold(&mut a.players[0], Item::WindCharge);
    a.players[0].pitch = DOWN;
    click_use(&mut a);
    assert!(a.players[0].wind_cooldown > 0.0);
    let mut top = 0.0_f32;
    for _ in 0..80 {
        let o = step0(&mut a, NOOP);
        assert_eq!(o[0].damage_taken, 0.0);
        top = top.max(a.players[0].pos.y);
    }
    assert!((4.0..9.0).contains(&top), "{top}");
    assert!(a.players[0].on_ground);
}

#[test]
fn a_pearl_takes_you_there_for_some_health() {
    let mut a = fight(Kit::Smp, 11.0);
    hold(&mut a.players[0], Item::EnderPearl);
    a.players[0].pitch = 0.3;
    let mut taken = click_use(&mut a)[0].damage_taken;
    for _ in 0..20 {
        taken += step0(&mut a, NOOP)[0].damage_taken;
    }
    let p = &a.players[0];
    assert!(p.pos.z > 3.0, "{:?}", p.pos);
    assert_eq!(p.counts[Item::EnderPearl.index()], 31);
    // Protection IV on everything and Feather Falling IV: 80% off.
    assert!((taken - 1.0).abs() < 1e-3, "{taken}");
}

#[test]
fn a_spear_stabs_from_two_to_four_and_a_half_blocks_and_lunges() {
    let dealt = |distance: f32| {
        let mut a = fight(Kit::Spear, distance);
        hold(&mut a.players[0], Item::Spear);
        a.players[0].pitch = 0.2;
        let hit = attack(&mut a)[0].damage_dealt;
        let speed = a.players[0].vel.z;
        assert_eq!(attack(&mut a)[0].damage_dealt, 0.0, "needs a full charge");
        (hit, speed)
    };
    assert_eq!(dealt(1.0).0, 0.0);
    assert!(dealt(3.5).0 > 0.0);
    assert_eq!(dealt(6.0).0, 0.0);
    let (_, speed) = dealt(6.0);
    assert!((speed - 0.458 * 3.0 * 0.2_f32.cos()).abs() < 0.01, "{speed}");
}

#[test]
fn a_levelled_spear_hurts_by_speed() {
    let dealt = |running: bool| {
        let mut a = fight(Kit::Spear, 8.0);
        a.players[0].pos.z = -3.0;
        a.players[1].pos.z = 7.0;
        hold(&mut a.players[0], Item::Spear);
        a.players[0].pitch = 0.05;
        if !running {
            a.players[0].pos.z = 4.0;
        }
        let act = Action { use_item: true, move_z: running as u8 as f32, sprint: running, ..NOOP };
        (0..40).map(|_| step0(&mut a, act)[0].damage_dealt).sum::<f32>()
    };
    assert_eq!(dealt(false), 0.0);
    assert!(dealt(true) > 0.0);
}

#[test]
fn switching_weapons_starts_the_charge_over() {
    let mut a = fight(Kit::Smp, 2.0);
    let other = keep(&a, 1);
    a.step(&[Action { slot: 3, ..NOOP }, other]);
    assert_eq!(a.players[0].time_since_last_attack, 0.0);
    // On the switching tick itself the old charge and speed still count.
    let mut a = fight(Kit::Smp, 2.0);
    a.players[0].pitch = 0.3;
    let hit = a.step(&[Action { slot: 3, attack: true, ..NOOP }, other])[0].damage_dealt;
    assert!(hit > 1.0, "{hit}");
}

#[test]
fn fall_damage_rounds_down() {
    let mut a = fight(Kit::Axe, 8.0);
    a.players[0].pos.y = 4.9;
    a.players[0].on_ground = false;
    let taken: f32 = (0..30).map(|_| step0(&mut a, NOOP)[0].damage_taken).sum();
    assert_eq!(taken, 1.0, "4.9 blocks");
}

#[test]
fn an_elytra_glides_and_a_rocket_pushes() {
    let mut a = fight(Kit::Vanilla, 9.0);
    hold(&mut a.players[0], Item::Elytra);
    click_use(&mut a);
    assert!(a.players[0].elytra_on);
    assert_eq!(a.players[0].armor.points, 12.0);
    let p = &mut a.players[0];
    p.pos.y = 20.0;
    p.pos.z = -10.0;
    p.on_ground = false;
    p.fall_distance = 0.0;
    step0(&mut a, Action { jump: true, ..NOOP });
    assert!(a.players[0].gliding);
    hold(&mut a.players[0], Item::FireworkRocket);
    click_use(&mut a);
    for _ in 0..6 {
        step0(&mut a, NOOP);
    }
    assert!(a.players[0].vel.z > 1.0, "{:?}", a.players[0].vel);
    // Take it off again: the chestplate is back.
    hold(&mut a.players[0], Item::Elytra);
    click_use(&mut a);
    assert_eq!(a.players[0].armor, loadout(Kit::Vanilla).armor);
}

#[test]
fn a_quick_charge_crossbow_shoots_three_slow_falling_arrows() {
    let mut a = fight(Kit::Vanilla, 6.0);
    hold(&mut a.players[0], Item::Crossbow);
    a.players[0].pitch = 0.05;
    for _ in 0..10 {
        step0(&mut a, Action { use_item: true, ..NOOP });
    }
    assert!(a.players[0].crossbow_loaded);
    assert!(a.projectiles.is_empty(), "needs another click");
    step0(&mut a, NOOP);
    step0(&mut a, Action { use_item: true, ..NOOP });
    assert_eq!(a.projectiles.len(), 3);
    for _ in 0..5 {
        step0(&mut a, NOOP);
    }
    assert!(a.players[1].effects.has(Effect::SlowFalling));
}

#[test]
fn a_thrown_potion_empties_its_slot() {
    let mut a = fight(Kit::Nethop, 9.0);
    let heal = Item::SplashHealing;
    let other = keep(&a, 1);
    a.step(&[Action { slot: 1, ..NOOP }, other]);
    a.players[0].pitch = DOWN;
    click_use(&mut a);
    let p = &a.players[0];
    assert_eq!((p.hotbar[1], p.held, p.counts[heal.index()]), (Item::Empty, Item::Empty, 17));
    assert_eq!(p.hotbar.iter().filter(|&&i| i == heal).count(), 4, "the others stay where they are");
    // The next one comes out of the inventory, not off the bar.
    a.step(&[Action { slot: HOTBAR_SLOTS + heal.index(), ..NOOP }, other]);
    let p = &a.players[0];
    assert_eq!(p.held, heal);
    assert_eq!(p.hotbar.iter().filter(|&&i| i == heal).count(), 5);
}

#[test]
fn a_potion_in_the_off_hand_is_thrown_with_the_sword_in_hand() {
    let mut a = fight(Kit::Pot, 9.0);
    let heal = Item::SplashHealing;
    let p = &a.players[0];
    assert_eq!((p.held, p.offhand, p.counts[heal.index()]), (Item::Sword, heal, 26));
    a.players[0].pitch = DOWN;
    click_use(&mut a);
    let p = &a.players[0];
    assert_eq!((p.held, p.offhand, p.counts[heal.index()]), (Item::Sword, Item::Empty, 25));
    assert_eq!(p.hotbar.iter().filter(|&&i| i == heal).count(), 8);
}

#[test]
fn only_the_knockback_sword_has_knockback() {
    let gear = loadout(Kit::Smp).gear;
    let knockback = |item| combat::weapon_for(item, item, &gear).knockback;
    assert_eq!((knockback(Item::Sword), knockback(Item::KnockbackSword), knockback(Item::Axe)), (0, 1, 0));
}

#[test]
fn a_golden_head_heals_four_hearts_once_every_ten_seconds() {
    let mut a = fight(Kit::Uhc, 9.0);
    a.players[0].hp = 5.0;
    hold(&mut a.players[0], Item::GoldenHead);
    for _ in 0..21 {
        step0(&mut a, Action { use_item: true, ..NOOP });
    }
    let heads = |a: &Arena| a.players[0].counts[Item::GoldenHead.index()];
    assert_eq!((heads(&a), a.players[0].absorption), (1, 4.0));
    for _ in 0..150 {
        step0(&mut a, Action { use_item: true, ..NOOP });
    }
    assert_eq!(heads(&a), 1, "still on cooldown");
    assert!((a.players[0].hp - 13.0).abs() < 0.2, "{}", a.players[0].hp);
    for _ in 0..80 {
        step0(&mut a, Action { use_item: true, ..NOOP });
    }
    assert_eq!(heads(&a), 0);
}

#[test]
fn a_splash_of_regeneration_heals_over_a_minute_and_a_half() {
    let mut a = fight(Kit::Pot, 9.0);
    a.players[0].hp = 5.0;
    a.players[0].food = 10.0; // no natural regeneration
    hold(&mut a.players[0], Item::SplashRegeneration);
    a.players[0].pitch = DOWN;
    click_use(&mut a);
    for _ in 0..300 {
        step0(&mut a, NOOP);
    }
    // Regeneration I gives 1 health every 50 ticks.
    assert!((10.0..=11.0).contains(&a.players[0].hp), "{}", a.players[0].hp);
}

#[test]
fn a_pot_match_starts_with_the_effects_running_for_90_seconds() {
    let mut a = fight(Kit::Pot, 20.0);
    let all = |a: &Arena| [Effect::Strength, Effect::Speed, Effect::Regeneration].map(|e| a.players[0].effects.has(e));
    assert_eq!(all(&a), [true; 3]);
    assert_eq!(a.players[0].counts[Item::SplashStrength.index()], 3, "without using up a potion");
    let keep = keep(&a, 0);
    for _ in 0..89 * 20 {
        a.step(&[keep, keep]);
    }
    assert_eq!(all(&a), [true; 3]);
    for _ in 0..2 * 20 {
        a.step(&[keep, keep]);
    }
    assert_eq!(all(&a), [false; 3], "90 s later they are gone");
    assert!(!fight(Kit::Sword, 9.0).players[0].effects.has(Effect::Speed));
}

#[test]
fn used_up_effect_potions_leave_the_healing_and_their_hotkey_does_nothing() {
    let mut a = fight(Kit::Pot, 9.0);
    a.players[0].spend_potions(&[Item::SplashStrength, Item::SplashSpeed], |have| have - 3);
    let left = |a: &Arena, item: Item| a.players[0].counts[item.index()];
    assert_eq!([left(&a, Item::SplashStrength), left(&a, Item::SplashSpeed), left(&a, Item::SplashRegeneration)], [0, 0, 3]);
    assert_eq!(left(&a, Item::SplashHealing), 26);
    step0(&mut a, Action { slot: HOTBAR_SLOTS + Item::SplashStrength.index(), ..NOOP });
    assert_eq!(a.players[0].held, Item::Sword);
}
