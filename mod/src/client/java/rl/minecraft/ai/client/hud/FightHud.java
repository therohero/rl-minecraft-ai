package rl.minecraft.ai.client.hud;

import java.util.Locale;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.world.entity.player.Player;
import rl.minecraft.ai.client.RlConfig;
import rl.minecraft.ai.client.combat.FightController;
import rl.minecraft.ai.client.hud.HudCanvas.Face;
import rl.minecraft.ai.client.net.InferenceClient;

/**
 * The top-left panel shown while {@code /fight} is active: what the bot is
 * doing, its target's health, how far away the target is compared to our
 * reach, the keys the bot holds and the hits of the fight. It only reads the
 * live {@link FightController} state - nothing here drives the fight.
 *
 * <p>It draws nothing while idle, while the vanilla HUD is hidden (F1), or
 * while the F3 debug screen is up.
 */
public final class FightHud {
    // Diamond armour on slate; red is only ever damage, gold only ever a warning.
    private static final int SLATE = 0xD9182231;
    private static final int GROOVE = 0xFF33435A;
    private static final int DIAMOND = 0xFF5CE1D6;
    private static final int DAMAGE = 0xFFFF5C6C;
    private static final int GOLD = 0xFFFFC857;
    private static final int TEXT = 0xFFF2F6FB;
    private static final int MUTED = 0xFFA3B3C6;

    /** Shrinks the whole panel; the sizes below are before that. */
    private static final float SIZE = 0.8f;
    private static final float MARGIN = 6;
    private static final float PAD = 7;
    private static final float WIDTH = 142;
    private static final float INNER = WIDTH - 2 * PAD;
    private static final float KEY = 12;
    private static final float GAP = 2;

    /** The range line ends at twice our reach. */
    private static final double RANGE_SPAN = 2.0;
    /** Fast enough to follow the fight, slow enough not to jitter. */
    private static final double RANGE_SPEED = 14.0;
    private static final double DAMAGE_TRAIL_SPEED = 3.0;
    private static final double SLOW_MS = 50.0; // one game tick
    private static final double TOO_SLOW_MS = 100.0;

    private static volatile int framesDrawn;

    private final FightController controller;
    private final double reach;

    private long lastFrameNanos;
    private int shownTargetId = -1;
    private double shownDistance;
    private double shownTrail;

    public FightHud(FightController controller, RlConfig config) {
        this.controller = controller;
        this.reach = config.reach;
    }

    /** Panels drawn so far; the selftest checks that this goes up. */
    public static int framesDrawn() {
        return framesDrawn;
    }

    /** Fabric {@code HudElement} entrypoint. */
    public void render(GuiGraphicsExtractor ctx) {
        if (controller.mode() == FightController.Mode.IDLE) return;
        Minecraft mc = Minecraft.getInstance();
        if (mc.player == null || mc.gui.hud.isHidden()) return;
        if (mc.debugEntries.isOverlayVisible()) return; // not showDebugScreen(): F3+B hitboxes count there

        Player target = controller.target();
        double distance = target == null ? Double.MAX_VALUE : FightStatus.distance(mc.player, target);
        if (target != null) animate(target, distance);
        else shownTargetId = -1;

        FightStatus status = FightStatus.of(mc, controller, distance, reach);
        boolean fighting = target != null && status.tone() == FightStatus.Tone.ACTIVE;
        boolean recording = controller.mode() == FightController.Mode.TRAINING;

        float height = 2 * PAD + 11
            + (status.hint() != null ? 11 : 0)
            + (fighting ? 82 : 0)
            + (recording ? 13 : 0);
        HudCanvas c = new HudCanvas(ctx, mc.font, mc.getWindow().getGuiScale(), SIZE);
        c.box(MARGIN, MARGIN, WIDTH, height, 5, SLATE);

        float x = MARGIN + PAD;
        float y = MARGIN + PAD;
        header(c, status, x, y);
        y += 11;
        if (status.hint() != null) {
            c.text(Face.TEXT, c.fit(Face.TEXT, status.hint(), INNER), x, y + 2, MUTED);
            y += 11;
        }
        if (fighting) {
            target(c, target, x, y + 6);
            range(c, distance, x, y + 30);
            keys(c, mc.options, x, y + 43);
            hits(c, x, y + 74);
            y += 82;
        }
        if (recording) recording(c, x, y + 5);
        framesDrawn++;
    }

    private void animate(Player target, double distance) {
        long now = System.nanoTime();
        double dt = Math.min(0.25, (now - lastFrameNanos) / 1e9);
        lastFrameNanos = now;
        double health = healthShare(target);
        if (target.getId() != shownTargetId) {
            shownTargetId = target.getId();
            shownDistance = distance;
            shownTrail = health;
            return;
        }
        shownDistance += (distance - shownDistance) * (1 - Math.exp(-RANGE_SPEED * dt));
        shownTrail = Math.max(health, shownTrail + (health - shownTrail) * (1 - Math.exp(-DAMAGE_TRAIL_SPEED * dt)));
    }

    private void header(HudCanvas c, FightStatus status, float x, float y) {
        int colour = switch (status.tone()) {
            case ACTIVE -> DIAMOND;
            case WAITING -> TEXT;
            case PROBLEM -> GOLD;
        };
        float titleSpace = INNER;
        InferenceClient ai = controller.inference();
        if (status.tone() != FightStatus.Tone.PROBLEM && ai != null && ai.latencyMs() >= 0) {
            double ms = ai.latencyMs();
            String reply = String.format(Locale.ROOT, "%.0f ms", ms);
            c.textRight(Face.TEXT, reply, x + INNER, y + 1, ms < SLOW_MS ? MUTED : ms < TOO_SLOW_MS ? GOLD : DAMAGE);
            titleSpace -= c.width(Face.TEXT, reply) + 4;
        }
        c.text(Face.TITLE, c.fit(Face.TITLE, status.title(), titleSpace), x, y, colour);
    }

    /** Name and health; what the last hit took stays red for a moment. */
    private void target(HudCanvas c, Player target, float x, float y) {
        String hp = (int) Math.ceil(target.getHealth()) + " HP";
        c.textRight(Face.TEXT, hp, x + INNER, y, TEXT);
        String name = c.fit(Face.TEXT, target.getName().getString(), INNER - c.width(Face.TEXT, hp) - 4);
        c.text(Face.TEXT, name, x, y, TEXT);

        float barY = y + 12;
        c.box(x, barY, INNER, 4, 2, GROOVE);
        c.box(x, barY, (float) (INNER * shownTrail), 4, 2, DAMAGE);
        c.box(x, barY, (float) (INNER * healthShare(target)), 4, 2, DIAMOND);
    }

    /** Where the target stands on a line from us to twice our reach; the lit part is in reach. */
    private void range(HudCanvas c, double distance, float x, float y) {
        float line = INNER - 32;
        boolean inReach = distance <= reach;
        c.box(x, y + 3, line, 2, 1, GROOVE);
        c.box(x, y + 3, (float) (line / RANGE_SPAN), 2, 1, inReach ? DIAMOND : HudCanvas.fade(DIAMOND, 0.45));
        float at = (float) (line * Math.clamp(shownDistance / (reach * RANGE_SPAN), 0.0, 1.0));
        c.box(x + at - 2.5f, y + 1.5f, 5, 5, 2.5f, inReach ? TEXT : MUTED);
        c.textRight(Face.TEXT, String.format(Locale.ROOT, "%.1f m", distance), x + INNER, y,
            inReach ? DIAMOND : MUTED);
    }

    private void keys(HudCanvas c, Options o, float x, float y) {
        float step = KEY + GAP;
        key(c, "W", o.keyUp, x + step, y, KEY);
        key(c, "A", o.keyLeft, x, y + step, KEY);
        key(c, "S", o.keyDown, x + step, y + step, KEY);
        key(c, "D", o.keyRight, x + 2 * step, y + step, KEY);

        float right = x + 3 * step + 4;
        float wide = (x + INNER - right - GAP) / 2;
        boolean attacking = controller.hits().ticksSinceSwing() <= 3; // a click is too short to see
        cap(c, "Sprint", o.keySprint.isDown(), right, y, wide);
        cap(c, "Jump", o.keyJump.isDown(), right + wide + GAP, y, wide);
        cap(c, "Attack", attacking, right, y + step, wide);
        cap(c, "Use", o.keyUse.isDown(), right + wide + GAP, y + step, wide);
    }

    private static void key(HudCanvas c, String label, KeyMapping key, float x, float y, float w) {
        cap(c, label, key.isDown(), x, y, w);
    }

    private static void cap(HudCanvas c, String label, boolean down, float x, float y, float w) {
        c.box(x, y, w, KEY, 2.5f, down ? DIAMOND : GROOVE);
        c.textCentred(Face.TEXT, label, x + w / 2, y + 2, down ? SLATE | 0xFF000000 : MUTED);
    }

    private void hits(HudCanvas c, float x, float y) {
        c.text(Face.TEXT, "Hits landed " + controller.hits().landed(), x, y, TEXT);
        c.textRight(Face.TEXT, "Taken " + controller.hits().taken(), x + INNER, y, TEXT);
    }

    private void recording(HudCanvas c, float x, float y) {
        int seconds = Math.max(0, controller.recordedTicks()) / 20;
        c.box(x, y + 2, 5, 5, 2.5f, DAMAGE);
        c.text(Face.TEXT, "Recording fight " + (controller.episodeIndex() + 1), x + 9, y, TEXT);
        c.textRight(Face.TEXT, String.format(Locale.ROOT, "%d:%02d", seconds / 60, seconds % 60),
            x + INNER, y, MUTED);
    }

    private static double healthShare(Player p) {
        return Math.clamp(p.getHealth() / Math.max(1.0f, p.getMaxHealth()), 0.0, 1.0);
    }
}
