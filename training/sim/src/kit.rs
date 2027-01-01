//! Per-kit item loadouts and the `Item` enum the policy selects between.
//!
//! The held-slot action either selects one of the 9 physical hotbar slots or
//! hotkeys an `Item` into the selected one (see `HOTBAR_ACTION_DIM`), so a kit
//! can carry more items than it has slots. A player tracks a per-item count in
//! `[u32; ITEM_COUNT]` indexed by `item as usize`.

use crate::combat::Armor;
use crate::config::{cfg, Kit};

/// Every item type. The discriminant order is load-bearing: it's the
/// categorical action index and the observation's `held` id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum Item {
    Empty = 0,
    Sword = 1,
    Axe = 2,
    Pickaxe = 3,
    Bow = 4,
    Crossbow = 5,
    Planks = 6,
    Cobweb = 7,
    WaterBucket = 8,
    LavaBucket = 9,
    GoldenApple = 10,
    GoldenHead = 11,
    // Splash potions. No kit carries these by default - they're opt-in via
    // `SimConfig::splash_potions`. Thrown with `use_item`; on impact they
    // apply a status effect in a radius (see `projectile`, `effects`).
    SplashHealing = 12,
    SplashHarming = 13,
    SplashPoison = 14,
    SplashSpeed = 15,
    SplashStrength = 16,
    SplashFireResistance = 17,
    /// Density + Wind Burst: the mace to fall on someone with.
    Mace = 18,
    BreachMace = 19,
    Spear = 20,
    WindCharge = 21,
    EnderPearl = 22,
    Totem = 23,
    EndCrystal = 24,
    Obsidian = 25,
    RespawnAnchor = 26,
    Glowstone = 27,
    Steak = 28,
    Shield = 29,
    Elytra = 30,
    FireworkRocket = 31,
    /// A sword with Knockback. SMP kits carry one next to the sword without.
    KnockbackSword = 32,
    SplashRegeneration = 33,
}

/// Every item in id order, the inverse of `Item::index`.
const ITEMS: [Item; ITEM_COUNT] = [
    Item::Empty,
    Item::Sword,
    Item::Axe,
    Item::Pickaxe,
    Item::Bow,
    Item::Crossbow,
    Item::Planks,
    Item::Cobweb,
    Item::WaterBucket,
    Item::LavaBucket,
    Item::GoldenApple,
    Item::GoldenHead,
    Item::SplashHealing,
    Item::SplashHarming,
    Item::SplashPoison,
    Item::SplashSpeed,
    Item::SplashStrength,
    Item::SplashFireResistance,
    Item::Mace,
    Item::BreachMace,
    Item::Spear,
    Item::WindCharge,
    Item::EnderPearl,
    Item::Totem,
    Item::EndCrystal,
    Item::Obsidian,
    Item::RespawnAnchor,
    Item::Glowstone,
    Item::Steak,
    Item::Shield,
    Item::Elytra,
    Item::FireworkRocket,
    Item::KnockbackSword,
    Item::SplashRegeneration,
];

/// Number of `Item` variants - width of the per-player count array and the
/// `inventory` observation block.
pub const ITEM_COUNT: usize = 34;

/// Physical hotbar slots (vanilla: keys 1-9).
pub const HOTBAR_SLOTS: usize = 9;

/// Width of the held-slot categorical action. `0..HOTBAR_SLOTS` selects a
/// physical slot; `HOTBAR_SLOTS..HOTBAR_ACTION_DIM` is a vanilla number-key
/// "hotkey": drop `Item` id `(a - HOTBAR_SLOTS)` into the currently selected
/// slot (`HOTBAR_SLOTS` itself = `Item::Empty` = clear the slot). One hotbar
/// op per tick - a slot action either selects or hotkeys, never both. The last
/// action is [`SWAP_HANDS_ACTION`].
pub const HOTBAR_ACTION_DIM: usize = HOTBAR_SLOTS + ITEM_COUNT + 1;

/// The F key: swap the held item with the one in the off-hand.
pub const SWAP_HANDS_ACTION: usize = HOTBAR_SLOTS + ITEM_COUNT;

impl Item {
    pub fn from_index(i: usize) -> Item {
        ITEMS.get(i).copied().unwrap_or(Item::Empty)
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn is_sword(self) -> bool {
        matches!(self, Item::Sword | Item::KnockbackSword)
    }

    /// Whether one slot holds several. What doesn't stack leaves its slot empty when used.
    pub fn stacks(self) -> bool {
        !(self.is_splash_potion() || matches!(self, Item::Totem | Item::WaterBucket | Item::LavaBucket))
    }

    pub fn is_ranged(self) -> bool {
        matches!(self, Item::Bow | Item::Crossbow)
    }

    pub fn is_placeable(self) -> bool {
        matches!(
            self,
            Item::Planks
                | Item::Cobweb
                | Item::WaterBucket
                | Item::LavaBucket
                | Item::Obsidian
                | Item::EndCrystal
                | Item::RespawnAnchor
                | Item::Glowstone
        )
    }

    pub fn is_food(self) -> bool {
        matches!(self, Item::GoldenApple | Item::GoldenHead | Item::Steak)
    }

    pub fn is_splash_potion(self) -> bool {
        matches!(
            self,
            Item::SplashHealing
                | Item::SplashHarming
                | Item::SplashPoison
                | Item::SplashSpeed
                | Item::SplashStrength
                | Item::SplashFireResistance
                | Item::SplashRegeneration
        )
    }

    pub fn is_mace(self) -> bool {
        matches!(self, Item::Mace | Item::BreachMace)
    }

    /// Thrown with a click and flying on its own: `projectile::throw_item`.
    pub fn is_throwable(self) -> bool {
        matches!(self, Item::EnderPearl | Item::WindCharge)
    }
}

/// A resolved kit: which items a player starts with (and how many), the
/// enchant levels, and the armor profile.
#[derive(Debug, Clone)]
pub struct Loadout {
    /// Starting count for every item type (0 = not in this kit).
    pub counts: [u32; ITEM_COUNT],
    /// Which `Item` sits in each physical hotbar slot (index 0 = key 1).
    /// `Item::Empty` is a real, selectable slot (empty hand). This is the
    /// vanilla-authentic "hotbar layout" a PvP player tunes; it's fixed per
    /// kit here rather than a client-side custom scan order.
    pub hotbar: [Item; HOTBAR_SLOTS],
    /// Hotbar slot the player has selected at spawn.
    pub default_slot: usize,
    /// Item the player holds at spawn (`hotbar[default_slot]`).
    pub default_held: Item,
    /// What the off-hand holds at spawn. Part of `counts`.
    pub offhand: Item,
    /// Loose arrows for the bow (the crossbow is loaded from the same pool).
    pub arrows: u32,
    /// Crossbow starts loaded with one bolt.
    pub crossbow_preloaded: bool,
    pub gear: Gear,
    pub armor: Armor,
    /// Splash potions whose effect a player has from the start, at full length.
    pub start_effects: &'static [Item],
}

/// The enchantment levels and tier of a kit's weapons and tools.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Gear {
    /// Netherite rather than diamond: +1 damage on sword, axe, pickaxe and spear.
    pub netherite: bool,
    pub sharpness: u32,
    pub axe_sharpness: u32,
    pub spear_sharpness: u32,
    /// Sword enchantments. `knockback` is what a config adds to every sword; a
    /// `KnockbackSword` always has Knockback I.
    pub sweeping: u32,
    pub fire_aspect: u32,
    pub knockback: u32,
    pub power: u32,
    pub flame: u32,
    pub punch: u32,
    pub piercing: u32,
    pub multishot: bool,
    pub quick_charge: u32,
    /// Pickaxe Efficiency: speeds up mining placed blocks.
    pub efficiency: u32,
    /// Axe Efficiency, for wood.
    pub axe_efficiency: u32,
    /// `Item::Mace` has Density and Wind Burst, `Item::BreachMace` Breach.
    pub density: u32,
    pub wind_burst: u32,
    pub breach: u32,
    pub lunge: u32,
    /// On the leggings: 0.15 more sneaking speed per level.
    pub swift_sneak: u32,
    /// Arrows are tipped with Slow Falling.
    pub slow_falling_arrows: bool,
}

/// Full diamond armour, 3 + 8 + 6 + 3 points and 2 toughness per piece, with
/// `protection` levels of Protection summed over the four pieces.
fn diamond(protection: f32) -> Armor {
    Armor { points: 20.0, toughness: 8.0, protection_epf: protection, ..Armor::default() }
}

/// Full netherite armour with Protection IV. It has the points of diamond, more
/// toughness, and 0.1 knockback resistance per piece.
fn netherite() -> Armor {
    Armor {
        points: 20.0,
        toughness: 12.0,
        protection_epf: 16.0,
        knockback_resistance: 0.4,
        ..Armor::default()
    }
}

/// Feather Falling IV: 3 protection points per level against falls.
const FEATHER_FALLING_4: f32 = 12.0;

impl Loadout {
    fn empty() -> Self {
        Loadout {
            counts: [0; ITEM_COUNT],
            hotbar: [Item::Empty; HOTBAR_SLOTS],
            default_slot: 0,
            default_held: Item::Sword,
            offhand: Item::Empty,
            arrows: 0,
            crossbow_preloaded: false,
            gear: Gear::default(),
            // 2x Protection IV + 2x Protection III.
            armor: diamond(2.0 * 4.0 + 2.0 * 3.0),
            start_effects: &[],
        }
    }

    fn give(&mut self, items: &[(Item, u32)]) {
        for &(item, count) in items {
            self.counts[item.index()] += count;
        }
    }

    /// Lay out the hotbar from key 1 on; the rest stays empty.
    fn lay_out(&mut self, items: &[Item]) {
        self.hotbar[..items.len()].copy_from_slice(items);
    }

    /// Netherite armour with Feather Falling IV boots, and Sharpness V weapons.
    fn netherite_gear(&mut self) {
        self.gear = Gear { netherite: true, sharpness: 5, axe_sharpness: 5, ..Gear::default() };
        self.armor = netherite();
        self.armor.fall_epf = FEATHER_FALLING_4;
    }
}

/// What a kit's players start with. uhc, nethop, smp, mace and spear are the kits MCTiers
/// posts on its Discord servers, vanilla (crystal) is from a screenshot of the kit and pot
/// from a player's description; sword and axe come from the Minecraft Wiki.
/// Left out: durability, bottles o' enchanting and the shulker box with spare potions.
pub fn loadout(kit: Kit) -> Loadout {
    let mut l = Loadout::empty();
    match kit {
        // Diamond sword, 2x Protection IV + 2x Protection III. No shield.
        Kit::Sword => {
            l.give(&[(Item::Sword, 1)]);
            l.lay_out(&[Item::Sword]);
        }
        // Nothing is enchanted.
        Kit::Axe => {
            l.give(&[(Item::Sword, 1), (Item::Axe, 1), (Item::Bow, 1), (Item::Crossbow, 1), (Item::Shield, 1)]);
            l.lay_out(&[Item::Sword, Item::Axe, Item::Bow, Item::Crossbow]);
            l.offhand = Item::Shield;
            l.arrows = 6;
            l.armor = diamond(0.0);
        }
        // Ultra Hardcore: placeables, buckets and golden apples, no natural regeneration.
        Kit::Uhc => {
            l.give(&[
                (Item::Sword, 1),
                (Item::Axe, 1),
                (Item::Pickaxe, 1),
                (Item::Bow, 1),
                (Item::Crossbow, 1),
                (Item::Planks, 128),
                (Item::Cobweb, 8),
                (Item::WaterBucket, 4),
                (Item::LavaBucket, 2),
                (Item::GoldenApple, 8),
                (Item::GoldenHead, 2),
                (Item::Shield, 1),
            ]);
            // The bow and pickaxe are in the inventory, a hotkey away.
            l.lay_out(&[
                Item::Sword,
                Item::Axe,
                Item::GoldenHead,
                Item::GoldenApple,
                Item::WaterBucket,
                Item::LavaBucket,
                Item::Crossbow,
                Item::Planks,
                Item::Cobweb,
            ]);
            l.offhand = Item::Shield;
            l.arrows = 10;
            l.crossbow_preloaded = true;
            l.gear = Gear {
                sharpness: 3,
                power: 1,
                piercing: 1,
                efficiency: 3,
                axe_efficiency: 3,
                ..Gear::default()
            };
            l.armor = diamond(4.0 * 3.0);
        }
        Kit::Pot => {
            l.give(&[
                (Item::Sword, 1),
                (Item::SplashHealing, 25),
                (Item::SplashStrength, 3),
                (Item::SplashSpeed, 3),
                (Item::SplashRegeneration, 3),
                (Item::Steak, 5),
            ]);
            l.lay_out(&[
                Item::Sword,
                Item::SplashHealing,
                Item::SplashStrength,
                Item::SplashSpeed,
                Item::SplashRegeneration,
                Item::Steak,
                Item::SplashHealing,
                Item::SplashHealing,
                Item::SplashHealing,
            ]);
            l.gear = Gear { sharpness: 5, ..Gear::default() };
            l.armor = diamond(4.0 * 4.0);
            l.armor.fall_epf = FEATHER_FALLING_4;
            // A match starts with all three running, without using up a potion.
            l.start_effects = &[Item::SplashStrength, Item::SplashSpeed, Item::SplashRegeneration];
        }
        Kit::Nethop => {
            l.netherite_gear();
            l.gear.sweeping = 3;
            l.give(&[
                (Item::KnockbackSword, 1),
                (Item::SplashHealing, 18),
                (Item::SplashStrength, 6),
                (Item::SplashSpeed, 6),
                (Item::GoldenApple, 64),
                (Item::Totem, 3),
            ]);
            l.lay_out(&[
                Item::KnockbackSword,
                Item::SplashHealing,
                Item::SplashHealing,
                Item::SplashHealing,
                Item::SplashHealing,
                Item::Totem,
                Item::SplashSpeed,
                Item::SplashStrength,
                Item::SplashHealing,
            ]);
            l.offhand = Item::GoldenApple;
        }
        Kit::Smp => {
            l.netherite_gear();
            l.gear.sweeping = 3;
            l.gear.fire_aspect = 2;
            l.gear.swift_sneak = 3;
            l.give(&[
                (Item::Sword, 1),
                (Item::KnockbackSword, 1),
                (Item::Axe, 1),
                (Item::Shield, 1),
                (Item::EnderPearl, 32),
                (Item::GoldenApple, 128),
                (Item::SplashStrength, 12),
                (Item::SplashSpeed, 12),
                (Item::SplashFireResistance, 3),
                (Item::Totem, 1),
            ]);
            l.lay_out(&[
                Item::Sword,
                Item::GoldenApple,
                Item::EnderPearl,
                Item::Axe,
                Item::KnockbackSword,
                Item::SplashStrength,
                Item::SplashSpeed,
                Item::SplashFireResistance,
                Item::Totem,
            ]);
            l.offhand = Item::Shield;
        }
        Kit::Mace => {
            l.netherite_gear();
            l.gear.density = 5;
            l.gear.wind_burst = 1;
            l.gear.breach = 4;
            l.give(&[
                (Item::Sword, 1),
                (Item::Axe, 1),
                (Item::Mace, 1),
                (Item::BreachMace, 1),
                (Item::Shield, 1),
                (Item::Elytra, 1),
                (Item::WindCharge, 128),
                (Item::EnderPearl, 48),
                (Item::GoldenApple, 128),
                (Item::SplashStrength, 11),
                (Item::SplashSpeed, 10),
                (Item::Totem, 2),
            ]);
            l.lay_out(&[
                Item::Sword,
                Item::Axe,
                Item::EnderPearl,
                Item::GoldenApple,
                Item::WindCharge,
                Item::Elytra,
                Item::Mace,
                Item::BreachMace,
                Item::Shield,
            ]);
            l.offhand = Item::Totem;
        }
        Kit::Spear => {
            l.netherite_gear();
            l.gear.density = 5;
            l.gear.wind_burst = 1;
            l.gear.spear_sharpness = 5;
            l.gear.lunge = 3;
            l.give(&[
                (Item::Sword, 1),
                (Item::Axe, 1),
                (Item::Spear, 1),
                (Item::Mace, 1),
                (Item::Shield, 1),
                (Item::WindCharge, 192),
                (Item::EnderPearl, 64),
                (Item::GoldenApple, 64),
                (Item::Steak, 64),
                (Item::SplashStrength, 10),
                (Item::SplashSpeed, 10),
                (Item::Totem, 2),
            ]);
            l.lay_out(&[
                Item::EnderPearl,
                Item::Sword,
                Item::Axe,
                Item::Steak,
                Item::WindCharge,
                Item::GoldenApple,
                Item::Spear,
                Item::Mace,
                Item::Shield,
            ]);
            l.default_slot = 1;
            l.offhand = Item::Totem;
        }
        // Crystal PvP. The chestplate and helmet have Protection IV, the leggings and
        // boots Blast Protection IV: 2 points per level against explosions, and 0.15
        // explosion knockback resistance per level, so 2 * 4 * 0.15 = 1.2, capped at 1.
        Kit::Vanilla => {
            l.netherite_gear();
            l.gear.sweeping = 3;
            l.armor = Armor {
                protection_epf: 8.0,
                blast_epf: 16.0,
                explosion_knockback_resistance: 1.0,
                fall_epf: 0.0,
                ..netherite()
            };
            l.gear.breach = 4;
            l.gear.efficiency = 5;
            l.gear.quick_charge = 3;
            l.gear.multishot = true;
            l.gear.slow_falling_arrows = true;
            l.give(&[
                (Item::KnockbackSword, 1),
                (Item::Axe, 1),
                (Item::Shield, 1),
                (Item::GoldenApple, 64),
                (Item::Obsidian, 128),
                (Item::EndCrystal, 128),
                (Item::RespawnAnchor, 64),
                (Item::Glowstone, 128),
                (Item::EnderPearl, 48),
                (Item::Totem, 14),
                (Item::Pickaxe, 1),
                (Item::BreachMace, 1),
                (Item::Crossbow, 1),
                (Item::Elytra, 1),
                (Item::FireworkRocket, 24),
            ]);
            l.lay_out(&[
                Item::KnockbackSword,
                Item::GoldenApple,
                Item::Shield,
                Item::Obsidian,
                Item::EndCrystal,
                Item::RespawnAnchor,
                Item::Glowstone,
                Item::EnderPearl,
                Item::Totem,
            ]);
            l.offhand = Item::Totem;
            l.arrows = 128;
        }
    }
    // A config can add splash potions and enchantments to any kit. The potions land
    // in `counts` (reachable by the "hotkey" action) but take no hotbar slot.
    let sp = &cfg().splash_potions;
    l.give(&[
        (Item::SplashHealing, sp.healing),
        (Item::SplashHarming, sp.harming),
        (Item::SplashPoison, sp.poison),
        (Item::SplashSpeed, sp.speed),
        (Item::SplashStrength, sp.strength),
    ]);
    let e = &cfg().enchants;
    let g = &mut l.gear;
    g.fire_aspect = g.fire_aspect.max(e.fire_aspect);
    g.flame = g.flame.max(e.flame);
    g.punch = g.punch.max(e.punch);
    g.knockback = g.knockback.max(e.knockback);
    let resistance = &mut l.armor.knockback_resistance;
    *resistance = resistance.max(e.knockback_resistance).clamp(0.0, 1.0);

    l.default_held = l.hotbar[l.default_slot];
    l
}
