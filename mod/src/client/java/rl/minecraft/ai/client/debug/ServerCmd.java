package rl.minecraft.ai.client.debug;

import net.minecraft.client.Minecraft;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import rl.minecraft.ai.client.RlMinecraftAiClient;

import java.util.List;
import java.util.function.Consumer;

/**
 * Runs vanilla commands from the debug harness. On an integrated (singleplayer)
 * server the command is executed on the server thread against a full-permission
 * {@code ServerCommandSource} that carries the player's entity, position and
 * world - so {@code /gamerule}, {@code /summon}, {@code /give @s}, {@code /tp}
 * etc. all work and self-selectors resolve. On a real server it falls back to
 * sending the command as the player (subject to that server's permissions).
 */
public final class ServerCmd {
    private ServerCmd() {}

    /** Run one command (with or without a leading '/'). Returns false if it could not be dispatched. */
    public static boolean run(Minecraft mc, String command, Consumer<Component> fb) {
        String cmd = Commands.trimOptionalPrefix(command.trim());
        if (cmd.isEmpty()) return false;

        MinecraftServer server = mc.getSingleplayerServer();
        if (server != null) {
            java.util.UUID uuid = mc.player == null ? null : mc.player.getUUID();
            server.execute(() -> {
                try {
                    // Console source == full permissions; graft on the player so @s and
                    // relative coords resolve. withSilent() keeps a locked / rejected
                    // gamerule from spamming chat (the test world locks a few).
                    CommandSourceStack src = server.createCommandSourceStack().withSuppressedOutput();
                    ServerPlayer sp = uuid == null ? null : server.getPlayerList().getPlayer(uuid);
                    if (sp != null) {
                        src = src.withEntity(sp).withPosition(sp.position()).withLevel(sp.level());
                    }
                    server.getCommands().performPrefixedCommand(src, cmd);
                } catch (Exception e) {
                    RlMinecraftAiClient.LOGGER.warn("debug cmd failed: /{} - {}", cmd, e.toString());
                    if (fb != null) fb.accept(Component.literal("§ccmd failed: " + e.getMessage()));
                }
            });
            return true;
        }

        if (mc.player != null) {
            mc.player.connection.sendCommand(cmd);
            return true;
        }

        if (fb != null) fb.accept(Component.literal("§cnot in a world"));
        return false;
    }

    /** Run several commands in order (integrated server only keeps their order deterministic). */
    public static void runAll(Minecraft mc, List<String> commands, Consumer<Component> fb) {
        for (String c : commands) {
            String t = c.strip();
            if (t.isEmpty() || t.startsWith("#")) continue;
            run(mc, t, fb);
        }
    }
}
