package rl.minecraft.ai.client.combat;

import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.AbstractClientPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.EntityHitResult;

/** Finds targetable players for {@link TargetLock}. */
public final class TargetSelector {
    private TargetSelector() {}

    /** Alive, not spectating or in creative (can't be hurt), not on {@code self}'s team, and not {@code self}. */
    public static boolean targetable(Player self, Entity e) {
        if (e == self || !(e instanceof Player p)) return false;
        return p.isAlive() && !p.isSpectator() && !p.isCreative() && !self.isAlliedTo(p);
    }

    /**
     * Nearest targetable player to {@code self}, within {@code maxRange} blocks
     * ({@code <= 0} = unlimited). {@code null} when no one qualifies.
     */
    public static Player nearest(ClientLevel world, Player self, double maxRange) {
        if (world == null || self == null) return null;
        double limitSq = maxRange > 0 ? maxRange * maxRange : Double.MAX_VALUE;
        Player best = null;
        double bestSq = limitSq;
        for (AbstractClientPlayer p : world.players()) {
            if (!targetable(self, p)) continue;
            double d = self.distanceToSqr(p);
            if (d < bestSq) {
                bestSq = d;
                best = p;
            }
        }
        return best;
    }

    /** Nearest targetable player whose feet are inside {@code box}. */
    public static Player nearestInBox(ClientLevel world, Player self, AABB box) {
        if (world == null || self == null || box == null) return null;
        Player best = null;
        double bestSq = Double.MAX_VALUE;
        for (AbstractClientPlayer p : world.players()) {
            if (!targetable(self, p) || !box.contains(p.position())) continue;
            double d = self.distanceToSqr(p);
            if (d < bestSq) {
                bestSq = d;
                best = p;
            }
        }
        return best;
    }

    /** Targetable player whose name matches {@code name} (case-insensitive). */
    public static Player byName(ClientLevel world, Player self, String name) {
        if (world == null || self == null || name == null) return null;
        for (AbstractClientPlayer p : world.players()) {
            if (targetable(self, p) && p.getName().getString().equalsIgnoreCase(name)) return p;
        }
        return null;
    }

    /** The player currently under the crosshair, if any (uses vanilla's pick result). */
    public static Player underCrosshair(Minecraft mc) {
        if (mc.hitResult instanceof EntityHitResult hit
            && mc.player != null && targetable(mc.player, hit.getEntity())) {
            return (Player) hit.getEntity();
        }
        return null;
    }
}
