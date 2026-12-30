package rl.minecraft.ai.client.combat;

import net.minecraft.client.player.LocalPlayer;
import net.minecraft.world.entity.player.Player;

/**
 * Counts the hits of a fight for the HUD. The server doesn't tell a client
 * whether its hit landed, so a hit counts as ours when the target starts its
 * hurt animation shortly after we swung.
 */
public final class HitCounter {
    /** How long a hit may take to come back from the server. */
    private static final int REPLY_TICKS = 20;

    private int landed;
    private int taken;
    private int ticksSinceSwing = Integer.MAX_VALUE;
    private int targetId = -1;
    private int targetHurt;
    private int selfHurt;

    /** Feed every tick; {@code target} may be {@code null}. */
    void tick(LocalPlayer self, Player target) {
        if (self.hurtTime > selfHurt) taken++;
        selfHurt = self.hurtTime;

        if (ticksSinceSwing < Integer.MAX_VALUE) ticksSinceSwing++;
        if (target == null) {
            targetId = -1;
            return;
        }
        boolean sameTarget = target.getId() == targetId;
        if (sameTarget && target.hurtTime > targetHurt && ticksSinceSwing <= REPLY_TICKS) landed++;
        targetId = target.getId();
        targetHurt = target.hurtTime;
    }

    void swung() {
        ticksSinceSwing = 0;
    }

    void reset() {
        landed = 0;
        taken = 0;
        ticksSinceSwing = Integer.MAX_VALUE;
        targetId = -1;
        targetHurt = 0;
        selfHurt = 0;
    }

    public int landed() {
        return landed;
    }

    public int taken() {
        return taken;
    }

    public int ticksSinceSwing() {
        return ticksSinceSwing;
    }
}
