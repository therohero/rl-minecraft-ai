package rl.minecraft.ai.client.combat;

import net.minecraft.core.component.DataComponents;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.alchemy.PotionContents;

/**
 * The item vocabulary the trained policy knows, mirroring
 * {@code training/sim/src/kit.rs}'s {@code Item} enum. The ordinal (0 =
 * EMPTY) is the on-wire id the observation uses for {@code self_held} and the
 * {@code hotbar} layout block, and {@code ordinal() - 1} indexes the
 * {@code inventory} count block (which omits EMPTY).
 */
public enum KitItem {
    EMPTY,
    SWORD,
    AXE,
    PICKAXE,
    BOW,
    CROSSBOW,
    PLANKS,
    COBWEB,
    WATER_BUCKET,
    LAVA_BUCKET,
    GOLDEN_APPLE,
    GOLDEN_HEAD,
    SPLASH_HEALING,
    SPLASH_HARMING,
    SPLASH_POISON,
    SPLASH_SPEED,
    SPLASH_STRENGTH;

    /** Number of real inventory item categories (everything except EMPTY). */
    public static final int COUNT = values().length - 1;

    /** Maps a live Minecraft stack to the kit's item, or EMPTY for anything unmodelled. */
    public static KitItem of(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return EMPTY;
        if (stack.is(Items.DIAMOND_SWORD) || stack.is(Items.NETHERITE_SWORD)
            || stack.is(Items.IRON_SWORD) || stack.is(Items.STONE_SWORD)
            || stack.is(Items.GOLDEN_SWORD) || stack.is(Items.WOODEN_SWORD)) return SWORD;
        if (stack.is(Items.DIAMOND_AXE) || stack.is(Items.NETHERITE_AXE)
            || stack.is(Items.IRON_AXE) || stack.is(Items.STONE_AXE)
            || stack.is(Items.GOLDEN_AXE) || stack.is(Items.WOODEN_AXE)) return AXE;
        if (stack.is(Items.DIAMOND_PICKAXE) || stack.is(Items.NETHERITE_PICKAXE)
            || stack.is(Items.IRON_PICKAXE) || stack.is(Items.STONE_PICKAXE)
            || stack.is(Items.GOLDEN_PICKAXE) || stack.is(Items.WOODEN_PICKAXE)) return PICKAXE;
        if (stack.is(Items.BOW)) return BOW;
        if (stack.is(Items.CROSSBOW)) return CROSSBOW;
        if (stack.is(Items.OAK_PLANKS) || stack.is(Items.SPRUCE_PLANKS)
            || stack.is(Items.BIRCH_PLANKS) || stack.is(Items.JUNGLE_PLANKS)
            || stack.is(Items.ACACIA_PLANKS) || stack.is(Items.DARK_OAK_PLANKS)
            || stack.is(Items.MANGROVE_PLANKS) || stack.is(Items.CHERRY_PLANKS)
            || stack.is(Items.CRIMSON_PLANKS) || stack.is(Items.WARPED_PLANKS)) return PLANKS;
        if (stack.is(Items.COBWEB)) return COBWEB;
        if (stack.is(Items.WATER_BUCKET)) return WATER_BUCKET;
        if (stack.is(Items.LAVA_BUCKET)) return LAVA_BUCKET;
        if (stack.is(Items.GOLDEN_APPLE)) return GOLDEN_APPLE;
        if (stack.is(Items.ENCHANTED_GOLDEN_APPLE)) return GOLDEN_HEAD;
        if (stack.is(Items.SPLASH_POTION)) return splashKind(stack);
        return EMPTY;
    }

    /** The splash potion this stack is, by its primary effect, or EMPTY. */
    private static KitItem splashKind(ItemStack stack) {
        PotionContents contents = stack.get(DataComponents.POTION_CONTENTS);
        if (contents == null) return EMPTY;
        for (var e : contents.getAllEffects()) {
            var t = e.getEffect();
            if (t == MobEffects.INSTANT_HEALTH) return SPLASH_HEALING;
            if (t == MobEffects.INSTANT_DAMAGE) return SPLASH_HARMING;
            if (t == MobEffects.POISON) return SPLASH_POISON;
            if (t == MobEffects.SPEED) return SPLASH_SPEED;
            if (t == MobEffects.STRENGTH) return SPLASH_STRENGTH;
        }
        return EMPTY;
    }

    public boolean isFood() {
        return this == GOLDEN_APPLE || this == GOLDEN_HEAD;
    }

    public boolean isSplashPotion() {
        return this == SPLASH_HEALING || this == SPLASH_HARMING || this == SPLASH_POISON
            || this == SPLASH_SPEED || this == SPLASH_STRENGTH;
    }

    /** A held item whose right-click raises a guard (closest live proxy for a raised shield). */
    public boolean isShieldish() {
        return this == SWORD || this == AXE || this == EMPTY;
    }

    public boolean isRanged() {
        return this == BOW || this == CROSSBOW;
    }

    public static boolean isArrow(ItemStack stack) {
        return stack.is(Items.ARROW) || stack.is(Items.SPECTRAL_ARROW) || stack.is(Items.TIPPED_ARROW);
    }
}
