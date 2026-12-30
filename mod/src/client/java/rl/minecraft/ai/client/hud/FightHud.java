package rl.minecraft.ai.client.hud;

import rl.minecraft.ai.client.combat.FightController;
import rl.minecraft.ai.client.net.InferenceClient;

import java.util.ArrayList;
import java.util.List;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.network.chat.Component;

/**
 * A small top-left readout shown while {@code /fight} is active: mode
 * (fight / train), the detected {@link rl.minecraft.ai.client.combat.Kit},
 * the current target and the inference-server round-trip. It reads the live
 * {@link FightController} state - nothing here drives the fight.
 *
 * <p>Registered once as a Fabric HUD element (see
 * {@code RlMinecraftAiClient}); it draws nothing while idle, while the
 * vanilla HUD is hidden (F1), or while the F3 debug screen is up.
 */
public final class FightHud {
    private static final int MARGIN = 4;   // gap from the screen edge
    private static final int PAD = 3;      // panel inner padding
    private static final int LINE_GAP = 2; // extra px between lines
    private static final int PANEL_ARGB = 0xA0000000;
    private static final int TEXT_ARGB = 0xFFFFFFFF;

    private final FightController controller;

    public FightHud(FightController controller) {
        this.controller = controller;
    }

    /** Fabric {@code HudElement} entrypoint. */
    public void render(GuiGraphicsExtractor ctx) {
        FightController.Mode mode = controller.mode();
        if (mode == FightController.Mode.IDLE) return;

        Minecraft mc = Minecraft.getInstance();
        if (mc.player == null || mc.gui.hud.isHidden()) return;
        if (mc.gui.hud.getDebugOverlay().showDebugScreen()) return;

        boolean training = mode == FightController.Mode.TRAINING;
        List<Component> lines = new ArrayList<>(5);
        lines.add(Component.literal(training ? "● RL TRAIN" : "● RL FIGHT")
            .withStyle(training ? ChatFormatting.LIGHT_PURPLE : ChatFormatting.GREEN));
        lines.add(kv("kit", controller.kitId()));
        String target = controller.targetLabel();
        lines.add(kv("target", target == null ? "none" : target));
        lines.add(serverLine(controller.inference()));
        if (training) {
            int t = controller.recordedTicks();
            if (t >= 0) lines.add(kv("recorded", t + "t"));
        }

        int textW = 0;
        for (Component line : lines) textW = Math.max(textW, mc.font.width(line));
        int lineH = mc.font.lineHeight + LINE_GAP;
        int panelW = textW + PAD * 2;
        int panelH = lineH * lines.size() - LINE_GAP + PAD * 2;

        int x = MARGIN;
        int y = MARGIN;
        ctx.fill(x, y, x + panelW, y + panelH, PANEL_ARGB);
        int ty = y + PAD;
        for (Component line : lines) {
            ctx.text(mc.font, line, x + PAD, ty, TEXT_ARGB);
            ty += lineH;
        }
    }

    private static Component kv(String key, String value) {
        return Component.literal(key + " ").withStyle(ChatFormatting.GRAY)
            .append(Component.literal(value).withStyle(ChatFormatting.WHITE));
    }

    private static Component serverLine(InferenceClient inference) {
        if (inference == null) return kv("server", "-");
        if (!inference.seenServer()) {
            String err = inference.lastError();
            String what = (err == null || err.isEmpty()) ? "connecting…" : "unreachable";
            return Component.literal("server ").withStyle(ChatFormatting.GRAY)
                .append(Component.literal(what).withStyle(ChatFormatting.RED));
        }
        double ms = inference.latencyMs();
        if (ms < 0) {
            return Component.literal("server ").withStyle(ChatFormatting.GRAY)
                .append(Component.literal("ok").withStyle(ChatFormatting.GREEN));
        }
        ChatFormatting colour = ms < 40 ? ChatFormatting.GREEN : ms < 90 ? ChatFormatting.YELLOW : ChatFormatting.RED;
        return Component.literal("server ").withStyle(ChatFormatting.GRAY)
            .append(Component.literal(String.format("%.0fms", ms)).withStyle(colour));
    }
}
