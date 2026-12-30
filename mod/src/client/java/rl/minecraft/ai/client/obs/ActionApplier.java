package rl.minecraft.ai.client.obs;

import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.network.protocol.game.ServerboundPunchPacket;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.inventory.ContainerInput;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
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
     * What one action did. {@code heldItemChanged} is a hotbar re-select or a
     * buried-item swap - the caller folds that into the reconstructed
     * {@code self_swap_lockout} observation timer, mirroring the modern
     * input-order lock-out.
     */
    public record Applied(boolean heldItemChanged, boolean attacked) {}

    /** Applies one action. */
    public static Applied apply(Minecraft client, Action a, Entity target, RlConfig cfg,
                                 ClientGuard guard, long tick) {
        LocalPlayer self = client.player;
        if (self == null) return new Applied(false, false);

        // --- look: plan this tick's virtual-mouse turn (applied per-frame by the guard) ---
        guard.planLook(self, Math.toDegrees(a.yawDelta()), Math.toDegrees(a.pitchDelta()));

        // --- movement keys ---
        boolean forward = a.moveZ() > MOVE_DEAD_ZONE;
        boolean back = a.moveZ() < -MOVE_DEAD_ZONE;
        // The sim's +x is (cos yaw, sin yaw), which is the player's left.
        boolean left = a.moveX() > MOVE_DEAD_ZONE;
        boolean right = a.moveX() < -MOVE_DEAD_ZONE;
        press(client.options.keyUp, forward);
        press(client.options.keyDown, back);
        press(client.options.keyLeft, left);
        press(client.options.keyRight, right);
        press(client.options.keyJump, a.jump());
        boolean sneak = guard.resolveSneak(a.sneak());
        press(client.options.keyShift, sneak);

        boolean canSprint = a.sprint() && forward && !sneak
            && self.getFoodData().getFoodLevel() > 6;
        press(client.options.keySprint, canSprint);
        self.setSprinting(canSprint);

        // --- hotbar selection (including a buried-item swap) ---
        boolean hotbarChanged = applyHeldSlot(client, self, a.heldSlot(), guard, tick);

        // --- attack vs use (mutually exclusive, like the sim) ---
        boolean attacked = false;
        if (a.attack() && target != null && client.gameMode != null && guard.aimSettled()) {
            if (self.getAttackStrengthScale(0.5f) >= 1.0f
                && crosshairOn(client, self, target, cfg)
                && guard.tryAttack()) {
                client.gameMode.attack(self, target);
                // Vanilla's order (Minecraft.startAttack): the swing is drawn here
                // and the server is told with a packet of its own.
                self.swing(InteractionHand.MAIN_HAND, self.getMainHandItem().getAttackAnimation(), false);
                self.connection.send(ServerboundPunchPacket.INSTANCE);
                attacked = true;
            }
        }
        press(client.options.keyAttack, false);
        press(client.options.keyUse, !attacked && a.useItem());
        return new Applied(hotbarChanged, attacked);
    }

    /** Release every input the mod drives - call when the controller stops. */
    public static void releaseAll(Minecraft client) {
        if (client.options == null) return;
        for (KeyMapping k : new KeyMapping[] {
            client.options.keyUp, client.options.keyDown, client.options.keyLeft,
            client.options.keyRight, client.options.keyJump, client.options.keyShift,
            client.options.keySprint, client.options.keyAttack, client.options.keyUse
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
    private static boolean applyHeldSlot(Minecraft client, LocalPlayer self, int heldSlot,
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
            if (KitItem.of(inv.getItem(i)) == want) {
                if (selectedBefore != i) inv.setSelectedSlot(i);
                return selectedBefore != i;
            }
        }

        // Buried in the main inventory: swap it into the currently selected
        // hotbar slot via the player's own (always-open, syncId 0) screen
        // handler - the same trick a vanilla client uses to drag an item
        // onto a number key, just without an InventoryScreen actually shown.
        if (self.containerMenu != self.inventoryMenu) return false; // some other GUI is open
        if (!guard.tryHotkeySwap(tick)) return false;
        // Main-inventory PlayerInventory indices (9..36) line up 1:1 with
        // PlayerScreenHandler slot ids; the hotbar range was already checked above.
        for (int i = hotbarSlots; i < MAIN_INVENTORY_SLOTS; i++) {
            if (KitItem.of(inv.getItem(i)) != want) continue;
            client.gameMode.handleContainerInput(self.inventoryMenu.containerId, i,
                selectedBefore, ContainerInput.SWAP, self);
            return true;
        }
        return false;
    }

    /**
     * The vanilla (and sim) hit rule: the view ray has to enter the target's
     * hitbox within reach of our eyes, with no block in the way first.
     */
    private static boolean crosshairOn(Minecraft client, LocalPlayer self, Entity target,
                                       RlConfig cfg) {
        Vec3 eye = self.getEyePosition();
        Vec3 end = eye.add(self.getViewVector(1.0f).scale(cfg.reach));
        Vec3 hit = target.getBoundingBox().contains(eye) ? eye
            : target.getBoundingBox().clip(eye, end).orElse(null);
        if (hit == null) return false;
        if (!cfg.requireLineOfSight || client.level == null) return true;
        BlockHitResult block = client.level.clip(new ClipContext(
            eye, hit, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, self));
        return block.getType() == HitResult.Type.MISS;
    }

    private static void press(KeyMapping key, boolean pressed) {
        if (key != null) key.setDown(pressed);
    }
}
