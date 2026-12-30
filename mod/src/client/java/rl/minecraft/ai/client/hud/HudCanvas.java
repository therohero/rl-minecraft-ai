package rl.minecraft.ai.client.hud;

import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.FontDescription;
import net.minecraft.network.chat.MutableComponent;
import net.minecraft.network.chat.Style;
import net.minecraft.resources.Identifier;
import rl.minecraft.ai.client.RlMinecraftAiClient;

/**
 * Drawing helpers for the HUD. Positions are in GUI units times {@code size},
 * but shapes are drawn in real screen pixels, so corners stay smooth at any
 * GUI scale.
 */
final class HudCanvas {
    /** The two HUD typefaces; characters they lack come from the game's font. */
    enum Face {
        TEXT("hud"), TITLE("hud_bold");

        private final Style style;

        Face(String id) {
            style = Style.EMPTY.withFont(new FontDescription.Resource(
                Identifier.fromNamespaceAndPath(RlMinecraftAiClient.MOD_ID, id)));
        }
    }

    private final GuiGraphicsExtractor ctx;
    private final Font font;
    private final float guiScale;
    private final float size;
    /** Screen pixels per HUD unit. */
    private final float scale;

    HudCanvas(GuiGraphicsExtractor ctx, Font font, double guiScale, float size) {
        this.ctx = ctx;
        this.font = font;
        this.guiScale = (float) guiScale;
        this.size = size;
        this.scale = this.guiScale * size;
    }

    /** A filled rectangle with rounded corners. */
    void box(float x, float y, float w, float h, float radius, int argb) {
        int x0 = Math.round(x * scale);
        int y0 = Math.round(y * scale);
        int x1 = Math.round((x + w) * scale);
        int y1 = Math.round((y + h) * scale);
        if (x1 <= x0 || y1 <= y0) return;
        int r = Math.min(Math.round(radius * scale), Math.min(x1 - x0, y1 - y0) / 2);

        ctx.pose().pushMatrix();
        ctx.pose().scale(1.0f / guiScale, 1.0f / guiScale);
        ctx.fill(x0, y0 + r, x1, y1 - r, argb);
        for (int row = 0; row < r; row++) {
            double up = r - row - 0.5;
            double inset = r - Math.sqrt(r * r - up * up);
            int whole = (int) Math.ceil(inset);
            int edge = fade(argb, whole - inset);
            for (int yy : new int[] {y0 + row, y1 - 1 - row}) {
                ctx.fill(x0 + whole, yy, x1 - whole, yy + 1, argb);
                if (whole > 0) {
                    ctx.fill(x0 + whole - 1, yy, x0 + whole, yy + 1, edge);
                    ctx.fill(x1 - whole, yy, x1 - whole + 1, yy + 1, edge);
                }
            }
        }
        ctx.pose().popMatrix();
    }

    void text(Face face, String s, float x, float y, int argb) {
        ctx.pose().pushMatrix();
        ctx.pose().translate(x * size, y * size);
        ctx.pose().scale(size, size);
        ctx.text(font, styled(face, s), 0, 0, argb, false);
        ctx.pose().popMatrix();
    }

    void textRight(Face face, String s, float right, float y, int argb) {
        text(face, s, right - width(face, s), y, argb);
    }

    void textCentred(Face face, String s, float centre, float y, int argb) {
        text(face, s, centre - width(face, s) / 2.0f, y, argb);
    }

    int width(Face face, String s) {
        return font.width(styled(face, s));
    }

    /** {@code s}, cut short with an ellipsis if it is wider than {@code max}. */
    String fit(Face face, String s, float max) {
        if (width(face, s) <= max) return s;
        int end = s.length();
        while (end > 0 && width(face, s.substring(0, end) + "…") > max) end--;
        return s.substring(0, end) + "…";
    }

    static int fade(int argb, double by) {
        int alpha = (int) Math.round((argb >>> 24) * Math.clamp(by, 0.0, 1.0));
        return alpha << 24 | argb & 0xFFFFFF;
    }

    private static MutableComponent styled(Face face, String s) {
        return Component.literal(s).withStyle(face.style);
    }
}
