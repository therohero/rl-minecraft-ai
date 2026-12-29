package rl.minecraft.ai.client.obs;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.network.ClientPlayerEntity;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.entity.Entity;
import net.minecraft.screen.slot.SlotActionType;
import net.minecraft.util.Hand;
import net.minecraft.util.hit.BlockHitResult;
import net.minecraft.util.hit.HitResult;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.RaycastContext;

import rl.minecraft.ai.client.RlConfig;
import rl.minecraft.ai.client.combat.ClientGuard;
import rl.minecraft.ai.client.combat.KitItem;
import rl.minecraft.ai.client.net.Action;

/**
 * Turns one decoded {@link Action} into real client input for the current
 * tick: movement keys, a humanised look (via {@link ClientGuard}), an attack
 * on the chosen target, use-item, and hotbar selection (including swapping a
 * buried kit item into the hotbar). Mirrors
 * {@code azalea_bot/src/main.rs::apply_action} plus its {@code guard} module
 * - lighter in places a *real* vanilla client already enforces for free
 * (jump only works on the ground, sprint cost is the real hunger bar, click
 * rate is the real attack cooldown), and adds what a real client can still
 * fake: rotation naturalism and hit legality (crosshair on the target's hitbox
 * within reach, line of sight, aim-settle). Use only on servers you are authorised to run bots on.
 */
public final class ActionApplier {
    private static final double MOVE_DEAD_ZONE = 0.25;
    /** Hotbar + main inventory; the indices past it are armour and off-hand. */
    private static final int MAIN_INVENTORY_SLOTS = 36;

    private ActionApplier() {}

    /**
     * Applies one action. Returns {@code true} if the held item's identity
     * changed this tick (a hotbar re-select or a buried-item swap) - the
     * caller folds that into the reconstructed {@code self_swap_lockout}
     * observation timer, mirroring the modern input-order lock-out.
     */
    public static boolean apply(MinecraftClient client, Action a, Entity target, RlConfig cfg,
                                 ClientGuard guard, long tick) {
        ClientPlayerEntity self = client.player;
        if (self == null) return false;

        // --- look: plan this tick's virtual-mouse turn (applied per-frame by the guard) ---
        guard.planLook(self, Math.toDegrees(a.yawDelta()), Math.toDegrees(a.pitchDelta()));

        // --- movement keys ---
        boolean forward = a.moveZ() > MOVE_DEAD_ZONE;
        boolean back = a.moveZ() < -MOVE_DEAD_ZONE;
        boolean right = a.moveX() > MOVE_DEAD_ZONE;
        boolean left = a.moveX() < -MOVE_DEAD_ZONE;
        press(client.options.forwardKey, forward);
        press(client.options.backKey, back);
        press(client.options.leftKey, left);
        press(client.options.rightKey, right);
        press(client.options.jumpKey, a.jump());
        boolean sneak = guard.resolveSneak(a.sneak());
        press(client.options.sneakKey, sneak);

        boolean canSprint = a.sprint() && forward && !sneak
            && self.getHungerManager().getFoodLevel() > 6;
        press(client.options.sprintKey, canSprint);
        self.setSprinting(canSprint);

        // --- hotbar selection (including a buried-item swap) ---
        boolean hotbarChanged = applyHeldSlot(client, self, a.heldSlot(), guard, tick);

        // --- attack vs use (mutually exclusive, like the sim) ---
        boolean attacked = false;
        if (a.attack() && target != null && client.interactionManager != null && guard.aimSettled()) {
            if (self.getAttackCooldownProgress(0.5f) >= 1.0f
                && crosshairOn(client, self, target, cfg)
                && guard.tryAttack()) {
                client.interactionManager.attackEntity(self, target);
                self.swingHand(Hand.MAIN_HAND);
                attacked = true;
            }
        }
        press(client.options.attackKey, false);
        press(client.options.useKey, !attacked && a.useItem());
        return hotbarChanged;
    }

    /** Release every input the mod drives - call when the controller stops. */
    public static void releaseAll(MinecraftClient client) {
        if (client.options == null) return;
        for (KeyBinding k : new KeyBinding[] {
            client.options.forwardKey, client.options.backKey, client.options.leftKey,
            client.options.rightKey, client.options.jumpKey, client.options.sneakKey,
            client.options.sprintKey, client.options.attackKey, client.options.useKey
        }) {
            press(k, false);
        }
        if (client.player != null) client.player.setSprinting(false);
    }

    /**
     * Resolves the policy's {@code held_slot} action, mirroring
     * {@code azalea_bot/src/main.rs::apply_held_slot}: {@code 0..hotbarSlots}
     * just selects that hotbar slot; higher values are a {@code KitItem}
     * hotkey, resolved the least-invasive way possible - select it if it's
     * already on the hotbar, otherwise swap it up from the main inventory
     * (rate-limited by {@code hotkey_swap_min_gap_ticks}, and only while no
     * other container screen is open). Returns whether the held item's
     * identity changed this tick.
     */
    private static boolean applyHeldSlot(MinecraftClient client, ClientPlayerEntity self, int heldSlot,
                                          ClientGuard guard, long tick) {
        int hotbarSlots = 9;
        if (heldSlot < 0) return false;
        var inv = self.getInventory();
        int selectedBefore = inv.getSelectedSlot();

        if (heldSlot < hotbarSlots) {
            if (selectedBefore != heldSlot) inv.setSelectedSlot(heldSlot);
            return selectedBefore != heldSlot;
        }

        int wantId = heldSlot - hotbarSlots; // KitItem ordinal
        if (wantId <= 0 || wantId >= KitItem.values().length) return false;
        KitItem want = KitItem.values()[wantId];

        for (int i = 0; i < hotbarSlots; i++) {
            if (KitItem.of(inv.getStack(i)) == want) {
                if (selectedBefore != i) inv.setSelectedSlot(i);
                return selectedBefore != i;
            }
        }

        // Buried in the main inventory: swap it into the currently selected
        // hotbar slot via the player's own (always-open, syncId 0) screen
        // handler - the same trick a vanilla client uses to drag an item
        // onto a number key, just without an InventoryScreen actually shown.
        if (self.currentScreenHandler != self.playerScreenHandler) return false; // some other GUI is open
        if (!guard.tryHotkeySwap(tick)) return false;
        // Main-inventory PlayerInventory indices (9..36) line up 1:1 with
        // PlayerScreenHandler slot ids; the hotbar range was already checked above.
        for (int i = hotbarSlots; i < MAIN_INVENTORY_SLOTS; i++) {
            if (KitItem.of(inv.getStack(i)) != want) continue;
            client.interactionManager.clickSlot(self.playerScreenHandler.syncId, i,
                selectedBefore, SlotActionType.SWAP, self);
            return true;
        }
        return false;
    }

    /**
     * The vanilla (and sim) hit rule: the view ray has to enter the target's
     * hitbox within reach of our eyes, with no block in the way first.
     */
    private static boolean crosshairOn(MinecraftClient client, ClientPlayerEntity self, Entity target,
                                       RlConfig cfg) {
        Vec3d eye = self.getEyePos();
        Vec3d end = eye.add(self.getRotationVec(1.0f).multiply(cfg.reach));
        Vec3d hit = target.getBoundingBox().contains(eye) ? eye
            : target.getBoundingBox().raycast(eye, end).orElse(null);
        if (hit == null) return false;
        if (!cfg.requireLineOfSight || client.world == null) return true;
        BlockHitResult block = client.world.raycast(new RaycastContext(
            eye, hit, RaycastContext.ShapeType.OUTLINE, RaycastContext.FluidHandling.NONE, self));
        return block.getType() == HitResult.Type.MISS;
    }

    private static void press(KeyBinding key, boolean pressed) {
        if (key != null) key.setPressed(pressed);
    }
}
