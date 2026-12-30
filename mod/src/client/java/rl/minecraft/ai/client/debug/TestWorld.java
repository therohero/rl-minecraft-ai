package rl.minecraft.ai.client.debug;

import net.fabricmc.fabric.api.client.screen.v1.Screens;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.AbstractWidget;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.ConfirmScreen;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.input.MouseButtonInfo;
import net.minecraft.network.chat.Component;
import rl.minecraft.ai.client.RlMinecraftAiClient;

import java.util.List;
import java.util.function.Consumer;

/**
 * Spins up a throwaway singleplayer world for testing the fight loop. Uses
 * vanilla's built-in test world ({@link CreateWorldScreen#testWorld} -
 * superflat, creative, cheats on) and then applies a deterministic gamerule
 * set so runs are repeatable:
 *
 * <pre>
 * advance_time=false, time=noon, advance_weather=false, weather clear,
 * spawn_mobs=false, mob_griefing=false, keep_inventory=true,
 * immediate_respawn=true, difficulty=normal, gamemode=survival
 * </pre>
 */
public final class TestWorld {
    private TestWorld() {}

    /** Gamerules applied on entry so a debug fight behaves the same every run. */
    public static final List<String> SETUP_COMMANDS = List.of(
        "gamerule advance_time false",
        "time set noon",
        "gamerule advance_weather false",
        "weather clear",
        "gamerule spawn_mobs false",
        "gamerule mob_griefing false",
        "gamerule keep_inventory true",
        "gamerule immediate_respawn true",
        "gamerule show_death_messages false",
        "difficulty normal",
        "gamemode survival @s"
    );

    /**
     * Create and load the vanilla test world. No-op with a message if already
     * in a world - quit to the title screen first, or use the running world.
     */
    public static void createOrLoad(Minecraft mc, Consumer<Component> fb) {
        if (mc.level != null) {
            fb.accept(Component.literal("§eAlready in a world. §7/rldebug world setup§e to (re)apply the "
                + "gamerules, or disconnect to the title screen first for a fresh one."));
            return;
        }
        fb.accept(Component.literal("§7Creating vanilla test world…"));
        mc.execute(() -> {
            try {
                CreateWorldScreen.testWorld(mc, () -> mc.gui.setScreen(new TitleScreen()));
            } catch (Throwable t) {
                RlMinecraftAiClient.LOGGER.warn("could not create test world", t);
                fb.accept(Component.literal("§ccould not create the test world (" + t.getMessage()
                    + ") - create one by hand and run /rldebug world setup"));
            }
        });
    }

    /**
     * {@link CreateWorldScreen#testWorld} only opens the create-world GUI;
     * a human still has to click "Create New World". For the unattended autorun
     * we press that button ourselves. Returns {@code true} once the click has
     * been dispatched (the screen is the test-world {@link CreateWorldScreen}
     * and its create button was found), {@code false} while we're not there yet.
     */
    public static boolean pressCreateButton(Minecraft mc) {
        return mc.gui.screen() instanceof CreateWorldScreen screen && press(screen, "selectWorld.create");
    }

    /** Answer Yes to the "experimental settings" question that vanilla asks about its test world. */
    public static boolean confirmExperimental(Minecraft mc) {
        return mc.gui.screen() instanceof ConfirmScreen screen && press(screen, "gui.yes");
    }

    private static boolean press(Screen screen, String key) {
        String want = Component.translatable(key).getString();
        for (AbstractWidget w : Screens.getWidgets(screen)) {
            if (w instanceof Button b && want.equals(b.getMessage().getString())) {
                if (!b.active) return false;   // still loading
                b.onPress(new MouseButtonInfo(0, 0));
                RlMinecraftAiClient.LOGGER.info("autorun: pressed '{}'", want);
                return true;
            }
        }
        return false;
    }

    /** (Re)apply the deterministic gamerule set to the world we're in. */
    public static void applySetup(Minecraft mc, Consumer<Component> fb) {
        if (mc.level == null) {
            fb.accept(Component.literal("§cnot in a world"));
            return;
        }
        ServerCmd.runAll(mc, SETUP_COMMANDS, fb);
        fb.accept(Component.literal("§aapplied test-world gamerules (" + SETUP_COMMANDS.size() + " commands)"));
    }
}
