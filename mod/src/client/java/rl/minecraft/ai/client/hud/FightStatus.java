package rl.minecraft.ai.client.hud;

import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.entity.player.Player;
import rl.minecraft.ai.client.combat.FightController;
import rl.minecraft.ai.client.combat.KitItem;
import rl.minecraft.ai.client.combat.TargetLock;
import rl.minecraft.ai.client.net.InferenceClient;

/** What the bot is doing right now, in words. */
record FightStatus(Tone tone, String title, String hint) {
    enum Tone { ACTIVE, WAITING, PROBLEM }

    /** A bit longer than a sword's cooldown, so a steady fight reads as one. */
    private static final int ATTACKING_TICKS = 16;

    static FightStatus of(Minecraft mc, FightController c, double distance, double reach) {
        InferenceClient ai = c.inference();
        String error = ai == null ? null : ai.lastError();
        if (error != null && !error.isEmpty()) {
            return error.startsWith("cannot reach")
                ? new FightStatus(Tone.PROBLEM, "AI server not reachable", "Start run_bot_mod.sh or .ps1")
                : new FightStatus(Tone.PROBLEM, "AI server error", "Run /fight status for details");
        }
        if (c.paused()) {
            return new FightStatus(Tone.WAITING, "Paused", "spectator".equals(c.pauseReason())
                ? "You are a spectator" : "Close the menu to go on");
        }
        LocalPlayer self = mc.player;
        if (!self.isAlive()) return new FightStatus(Tone.WAITING, "Died", "Respawn to go on");
        if (ai == null || !ai.seenServer()) {
            return new FightStatus(Tone.WAITING, "Connecting to the AI", null);
        }
        if (c.target() == null) {
            return c.targetKind() == TargetLock.Kind.PASSIVE
                ? new FightStatus(Tone.WAITING, "Waiting to be hit", "Or use /fight target <name>")
                : new FightStatus(Tone.WAITING, "Looking for the target", "No one to fight in sight");
        }
        return new FightStatus(Tone.ACTIVE, activity(mc.options, self, c, distance, reach), null);
    }

    private static String activity(Options keys, LocalPlayer self, FightController c,
                                   double distance, double reach) {
        if (self.isUsingItem()) {
            KitItem item = KitItem.of(self.getUseItem());
            if (item.isFood()) return "Eating";
            if (item.isRanged()) return "Aiming the bow";
            return "Blocking";
        }
        if (distance <= reach + 1.0 && c.hits().ticksSinceSwing() <= ATTACKING_TICKS) return "Attacking";
        if (keys.keyDown.isDown()) return "Backing off";
        if (distance <= reach) return "In reach";
        if (keys.keyUp.isDown()) return "Closing in";
        return "Keeping distance";
    }

    /** Blocks from our eyes to the nearest point of the target's hitbox, as reach is measured. */
    static double distance(LocalPlayer self, Player target) {
        return Math.sqrt(target.getBoundingBox().distanceToSqr(self.getEyePosition()));
    }
}
