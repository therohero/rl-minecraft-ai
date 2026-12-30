package rl.minecraft.ai.client.debug;

import java.nio.file.Files;
import java.nio.file.Path;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import rl.minecraft.ai.client.RlMinecraftAiClient;

/** Saves what the client shows to {@code <game dir>/rl-debug/<name>.png}, to judge the HUD in a headless run. */
final class DebugShot {
    private DebugShot() {}

    static void take(Minecraft mc, String name) {
        Path out = FabricLoader.getInstance().getGameDir().resolve("rl-debug").resolve(name + ".png");
        Screenshot.takeScreenshot(mc.gameRenderer.mainRenderTarget(), image -> {
            try (image) {
                Files.createDirectories(out.getParent());
                image.writeToFile(out);
            } catch (Exception e) {
                RlMinecraftAiClient.LOGGER.warn("could not save {}", out, e);
            }
        });
    }
}
