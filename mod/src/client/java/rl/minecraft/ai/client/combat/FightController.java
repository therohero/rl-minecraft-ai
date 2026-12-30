package rl.minecraft.ai.client.combat;

import com.google.gson.JsonObject;
import rl.minecraft.ai.client.RlConfig;
import rl.minecraft.ai.client.RlMinecraftAiClient;
import rl.minecraft.ai.client.data.EpisodeRecorder;
import rl.minecraft.ai.client.net.Action;
import rl.minecraft.ai.client.net.InferenceClient;
import rl.minecraft.ai.client.net.Spec;
import rl.minecraft.ai.client.obs.ActionApplier;
import rl.minecraft.ai.client.obs.ObservationBuilder;

import java.util.function.BiConsumer;
import java.util.function.Consumer;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.ChatScreen;
import net.minecraft.client.gui.screens.DeathScreen;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.multiplayer.ServerData;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.GameType;

/**
 * The brain behind {@code /fight}. Each client tick it resolves a target
 * (passive by default - see {@link TargetLock}), builds the trained
 * observation, asks the inference server for an action (off-thread), and
 * applies the freshest answer through the {@link ClientGuard}. In
 * {@code train} mode it streams {@code (observation, action)} to disk via
 * {@link EpisodeRecorder}, <b>one file per fight</b>: {@link DeathWatch} and
 * the kill detector cut a new episode on every death / kill so the offline
 * trainer gets clean per-fight returns even on a live server.
 *
 * <p>Server-safety features: passive targeting, {@link #setTarget} locks,
 * auto-pause while a GUI is open or you're a spectator, robust death
 * detection (including a plugin that cancels the vanilla death), and
 * {@code /fight stopfightingtoggle} to choose whether a death hands control
 * back or just rolls to the next episode.
 */
public final class FightController {
    public enum Mode { IDLE, FIGHTING, TRAINING }

    private final RlConfig cfg;
    private final TargetLock lock = new TargetLock();

    private volatile Mode mode = Mode.IDLE;
    private volatile Spec spec = Spec.DEFAULT;
    private InferenceClient inference;
    private EpisodeRecorder recorder;
    private volatile ClientGuard guard;
    private DeathWatch deathWatch;
    private Kit kit = Kit.SWORD;
    private boolean fightThroughDeath;
    private String matchTag = "real";

    // reconstructed self-timers (see ObservationBuilder)
    private int bowDrawTicks = 0;
    private int ticksSinceSwap = 99;
    private int lastSelectedSlot = -1;
    private long lastLogTick = 0;
    private long tick = 0;
    private LocalPlayer lastSelfSeen;
    private String lastDim;
    private int prevHurtTime = 0;
    private boolean pendingRearm = false;

    // pause state (GUI open / spectator)
    private boolean paused = false;
    private volatile String pauseReasonLabel = null;

    // Dev-only observation/action tap (see client/debug/DebugHarness). null in a
    // released build - one volatile read + null check per active tick.
    private volatile BiConsumer<JsonObject, Action> tickTap = null;

    // who last damaged us - the target while passive, and /fight target last
    private Player lastAttacker;

    // per-episode outcome tracking
    private boolean sawEnemy = false;
    private double lastSelfHp = Double.NaN;
    private double lastEnemyHp = Double.NaN;
    private Player lastTarget = null;
    private String outcome = "unknown";
    private String outcomeReason = "in progress";
    private int disengageCounter = 0;

    // Live snapshot for the HUD overlay (see hud/FightHud).
    private volatile String targetLabel = null;
    private Player target = null;
    private final HitCounter hits = new HitCounter();

    public FightController(RlConfig cfg) {
        this.cfg = cfg;
        this.fightThroughDeath = cfg.fightThroughDeath;
    }

    public Mode mode() {
        return mode;
    }

    public String kitId() {
        return kit.id;
    }

    public String targetLabel() {
        return targetLabel;
    }

    /** Who the bot is fighting right now, or {@code null}. Client thread only. */
    public Player target() {
        return target;
    }

    /** How the target is chosen; see {@link TargetLock}. */
    public TargetLock.Kind targetKind() {
        return lock.kind();
    }

    /** Hits landed and taken since this session started. */
    public HitCounter hits() {
        return hits;
    }

    public InferenceClient inference() {
        return inference;
    }

    /** Ticks recorded in the current episode, or -1 when not recording. */
    public int recordedTicks() {
        EpisodeRecorder r = recorder;
        return r == null ? -1 : r.ticks();
    }

    // ---- read-only introspection for the dev debug harness (client/debug) ----

    /** Whether the tick loop is currently paused (GUI open / spectator). */
    public boolean paused() {
        return paused;
    }

    /** Why the loop is paused, or {@code null} when running. */
    public String pauseReason() {
        return pauseReasonLabel;
    }

    /** Client ticks since this session started. */
    public long tick() {
        return tick;
    }

    /** The live {@link ClientGuard} for this session, or {@code null} when idle. */
    public ClientGuard guard() {
        return guard;
    }

    /** Index of the episode currently being recorded, or -1 when not recording. */
    public int episodeIndex() {
        EpisodeRecorder r = recorder;
        return r == null ? -1 : r.episodeIndex();
    }

    /** The current episode's running outcome verdict. */
    public String outcome() {
        return outcome;
    }

    /** File the recorder is currently writing, or {@code null} when not recording. */
    public java.nio.file.Path currentEpisodeFile() {
        EpisodeRecorder r = recorder;
        return r == null ? null : r.file();
    }

    /**
     * Install a per-active-tick tap of {@code (observation, action)} - the exact
     * pair sent to / received from the inference server ({@code action} is
     * {@code null} on a tick with no fresh reply). Dev debug harness only; pass
     * {@code null} to remove.
     */
    public void setTickTap(BiConsumer<JsonObject, Action> tap) {
        this.tickTap = tap;
    }

    // ------------------------------------------------------------------ commands

    /** Start (or restart) fighting. {@code train} records; {@code practice} tags the data. */
    public synchronized void start(boolean train, boolean practice, Consumer<Component> feedback) {
        Minecraft mc = Minecraft.getInstance();
        if (mc.player == null || mc.level == null) {
            feedback.accept(Component.literal("§cnot in a world"));
            return;
        }
        stopInternal(mc, "unknown", "restarted");

        this.kit = Kit.detect(mc.player);
        this.inference = new InferenceClient(cfg.inferenceUrl, cfg.specUrl);
        this.guard = new ClientGuard(cfg, resolveSensitivity(mc));
        this.deathWatch = new DeathWatch(cfg);
        this.spec = Spec.DEFAULT;
        this.matchTag = practice ? "practice" : "real";
        this.lastDim = mc.level.dimension().identifier().toString();
        lock.passive();
        fetchSpecAsync();

        if (train) {
            try {
                this.recorder = EpisodeRecorder.start(cfg.datasetDir, kit, serverTag(mc), matchTag);
            } catch (Exception e) {
                feedback.accept(Component.literal("§ccould not open dataset dir: " + e.getMessage()));
                return;
            }
            this.mode = Mode.TRAINING;
            feedback.accept(Component.literal("§arecording §e" + kit.id + "§a training ("
                + matchTag + ") - one file per fight, /fight stop to end."));
            feedback.accept(Component.literal("§7 -> " + recorder.sessionDir()
                + " §8(offline-train later: ./run_train_mod.sh)"));
        } else {
            this.mode = Mode.FIGHTING;
            feedback.accept(Component.literal("§afighting (kit: §e" + kit.id + "§a) - /fight stop to end"));
        }
        feedback.accept(Component.literal("§7target: §fpassive§7 - it won't attack anyone until they hit "
            + "you or you run §f/fight target <name>"));
        RlMinecraftAiClient.LOGGER.info("fight start: mode={} kit={} match={} inference={}",
            mode, kit.id, matchTag, cfg.inferenceUrl);
    }

    public synchronized void stop(Consumer<Component> feedback) {
        Minecraft mc = Minecraft.getInstance();
        boolean wasActive = mode != Mode.IDLE;
        boolean wasTraining = mode == Mode.TRAINING && recorder != null;
        int episodes = wasTraining ? recorder.episodeIndex() : 0;
        int total = wasTraining ? recorder.totalTicks() : 0;
        stopInternal(mc, sawEnemy ? outcome : "unknown", "manual stop");
        if (wasTraining) {
            feedback.accept(Component.literal("§estopped - recorded §f" + total + "§e ticks across §f"
                + (episodes + 1) + "§e episode(s). Offline-train: §f./run_train_mod.sh"));
        } else {
            feedback.accept(Component.literal(wasActive ? "§estopped" : "§7not fighting"));
        }
    }

    public synchronized void toggleFightThroughDeath(Consumer<Component> feedback) {
        fightThroughDeath = !fightThroughDeath;
        feedback.accept(Component.literal("§efight-through-death: §f" + (fightThroughDeath ? "ON" : "OFF")
            + "§7 - " + (fightThroughDeath
                ? "a death just rolls to the next episode, control stays with the bot"
                : "a death hands control back to you")));
    }

    /** {@code /fight target <spec>}: passive | auto | nearest | look | last | region | <name>. */
    public synchronized void setTarget(String spec, Consumer<Component> fb) {
        Minecraft mc = Minecraft.getInstance();
        if (mode == Mode.IDLE || mc.player == null || mc.level == null) {
            fb.accept(Component.literal("§7not fighting"));
            return;
        }
        String s = spec == null ? "" : spec.trim();
        switch (s.toLowerCase()) {
            case "", "?", "status" -> describeTarget(fb);
            case "clear", "none", "passive" -> {
                lock.passive();
                lastAttacker = null;
                fb.accept(Component.literal("§etarget: §fpassive§e (fight back only)"));
            }
            case "auto" -> {
                lock.auto();
                fb.accept(Component.literal("§6target: §fauto§6 - nearest player. Use only where "
                    + "you're authorised to; it will swing at bystanders."));
            }
            case "nearest" -> {
                Player n = TargetSelector.nearest(mc.level, mc.player, 0);
                if (n == null) {
                    fb.accept(Component.literal("§7no targetable player nearby"));
                } else {
                    lock.byEntity(n.getId());
                    fb.accept(Component.literal("§etarget locked: §f" + n.getName().getString()));
                }
            }
            case "look", "crosshair" -> {
                Player n = TargetSelector.underCrosshair(mc);
                if (n == null) {
                    fb.accept(Component.literal("§7you're not looking at a player"));
                } else {
                    lock.byEntity(n.getId());
                    fb.accept(Component.literal("§etarget locked: §f" + n.getName().getString()));
                }
            }
            case "last", "me" -> {
                if (lastAttacker == null) {
                    fb.accept(Component.literal("§7nobody has hit you yet"));
                } else {
                    lock.byName(lastAttacker.getName().getString());
                    fb.accept(Component.literal("§etarget locked: §f" + lastAttacker.getName().getString()));
                }
            }
            case "region" -> {
                BlockPos p = mc.player.blockPosition();
                if (lock.regionCorner(p)) {
                    fb.accept(Component.literal("§eregion set §7- engaging any player inside it"));
                } else {
                    fb.accept(Component.literal("§7region corner 1 set - run §f/fight target region§7 "
                        + "again at the opposite corner"));
                }
            }
            default -> {
                lock.byName(s);
                Player n = TargetSelector.byName(mc.level, mc.player, s);
                fb.accept(Component.literal("§etarget: §fname=" + s
                    + (n == null ? "§7 (not visible right now)" : "")));
            }
        }
    }

    public void describeTarget(Consumer<Component> fb) {
        String extra = lastAttacker != null ? " §8(last hit by " + lastAttacker.getName().getString() + ")" : "";
        fb.accept(Component.literal("§7target lock: §f" + lock.describe() + extra));
    }

    public void status(Consumer<Component> feedback) {
        Minecraft mc = Minecraft.getInstance();
        String server;
        if (inference == null) {
            server = "§7-";
        } else if (inference.seenServer()) {
            double ms = inference.latencyMs();
            server = ms < 0 ? "§aok" : String.format("§aok §7(%.0fms)", ms);
        } else {
            String err = inference.lastError();
            server = (err == null || err.isEmpty()) ? "§eno reply yet" : "§c" + err;
        }
        int ep = recorder == null ? -1 : recorder.episodeIndex();
        feedback.accept(Component.literal(String.format(
            "§7mode=§f%s §7kit=§f%s §7target=§f%s%s §7inference=%s%s",
            mode, kit.id, lock.describe(), paused ? " §c[paused]" : "",
            server, ep >= 0 ? " §7episode=§f" + ep : "")));
        feedback.accept(Component.literal("§7fight-through-death=§f" + (fightThroughDeath ? "on" : "off")
            + "§7  (toggle: §f/fight stopfightingtoggle§7)"));
    }

    // ------------------------------------------------------------------ tick loop

    /** Called from a client-tick event before vanilla input is polled. */
    public void onClientTick(Minecraft mc) {
        if (mode == Mode.IDLE) return;
        tick++;
        target = null; // set again below, once we know we're alive and not paused
        LocalPlayer self = mc.player;
        ClientLevel world = mc.level;
        if (self == null || world == null) {
            ActionApplier.releaseAll(mc);
            lastSelfSeen = null;
            return;
        }

        GameType gm = gameMode(mc);

        String dim = world.dimension().identifier().toString();

        // --- respawn / new player-entity instance (== a death mid-fight, unless a
        //     portal caused it - the dimension branch below handles that) ---
        if (self != lastSelfSeen) {
            boolean hadPrevious = lastSelfSeen != null;
            lastSelfSeen = self;
            if (guard != null) guard.onRespawn();
            bowDrawTicks = 0;
            ticksSinceSwap = 99;
            lastSelectedSlot = -1;
            prevHurtTime = 0;
            lastAttacker = null;
            if (hadPrevious && dim.equals(lastDim)) {
                String r = deathWatch.onPlayerEntitySwapped();
                if (r != null && handleDeath(mc, r)) return;
            }
            deathWatch.reset();
        }

        // --- dimension change (portal etc.) - an episode boundary, not a stop ---
        if (!dim.equals(lastDim)) {
            lastDim = dim;
            if (mode == Mode.TRAINING && recorder != null) {
                recorder.endEpisode("unknown", "dimension change", lastSelfHp,
                    sawEnemy ? lastEnemyHp : Double.NaN);
            }
            resetEpisodeOutcome();
            deathWatch.reset();
            if (guard != null) guard.onRespawn();
        }

        // --- death detection: BEFORE the pause gate, so the death screen
        //     (which is a Screen) is read as a death, not a pause ---
        if (!self.isAlive()) {
            String r = deathWatch.poll(self, world, gm);
            if (r != null && handleDeath(mc, r)) return;
            ActionApplier.releaseAll(mc);
            return;
        }
        if (pendingRearm && self.getHealth() > cfg.deathHpFloor) {
            deathWatch.rearm();
            pendingRearm = false;
        }
        String death = deathWatch.poll(self, world, gm);
        if (death != null && handleDeath(mc, death)) return;

        // --- pause gate (GUI open / spectator, while alive) ---
        String pause = pauseReason(mc);
        if (pause != null) {
            enterPause(mc, pause);
            return;
        }
        leavePause();

        // --- who last hit us ---
        trackAttacker(self, world);

        // --- resolve the target ---
        target = lock.resolve(world, self, cfg, lastAttacker);
        hits.tick(self, target);
        targetLabel = target == null ? (lock.kind() == TargetLock.Kind.PASSIVE ? "passive" : null)
            : target.getName().getString() + String.format(" %.1fm", self.distanceTo(target));

        // --- per-episode outcome tracking + kill/disengage episode boundaries ---
        trackOutcome(self, target);

        // --- reconstructed timers (self_bow_draw / self_swap_lockout) ---
        int selected = self.getInventory().getSelectedSlot();
        ticksSinceSwap = (lastSelectedSlot >= 0 && selected != lastSelectedSlot) ? 0 : ticksSinceSwap + 1;
        lastSelectedSlot = selected;
        boolean drawingBow = self.isUsingItem() && KitItem.of(self.getUseItem()) == KitItem.BOW;
        bowDrawTicks = drawingBow ? bowDrawTicks + 1 : 0;
        double bowDraw = bowDrawTicks / Math.max(1.0, spec.bowMaxDrawSeconds * 20.0);
        double swapLockout = ticksSinceSwap == 0 ? 1.0 : 0.0;

        JsonObject obs = ObservationBuilder.build(mc, self, world, spec, bowDraw, swapLockout);
        inference.requestAsync(obs);

        Action action = inference.latestAction();
        if (action != null) {
            ActionApplier.Applied applied = ActionApplier.apply(mc, action, target, cfg, guard, tick);
            if (applied.heldItemChanged()) ticksSinceSwap = 0;
            if (applied.attacked()) hits.swung();
            if (mode == Mode.TRAINING && recorder != null) {
                recorder.record(obs, action, target == null ? null : target.getName().getString());
            }
        } else if (tick - lastLogTick > 60 && !inference.seenServer()) {
            lastLogTick = tick;
            String err = inference.lastError();
            if (err == null || err.isEmpty()) {
                self.sendSystemMessage(Component.literal("§6[rl] waiting for the inference server at "
                    + cfg.inferenceUrl + " - start it with ./run_bot_mod.sh (Windows: run_bot_mod.ps1)"));
            } else {
                self.sendSystemMessage(Component.literal("§c[rl] " + err
                    + " §7- start the server with ./run_bot_mod.sh "
                    + "(Windows: run_bot_mod.ps1); if the shapes mismatch, the model is too old"));
            }
        }

        BiConsumer<JsonObject, Action> tap = tickTap;
        if (tap != null) tap.accept(obs, action);
    }

    /**
     * Called every render frame: hand the guard the current fraction of this
     * tick so it can glide the rotation to the framerate instead of stepping
     * once per tick. Cheap no-op when idle / paused / dead.
     */
    public void onRenderFrame() {
        if (mode == Mode.IDLE || paused) return;
        ClientGuard g = guard;
        if (g == null) return;
        LocalPlayer self = Minecraft.getInstance().player;
        if (self != null && self.isAlive()) g.applyFrame(self);
    }

    // ------------------------------------------------------------------ helpers

    private String pauseReason(Minecraft mc) {
        LocalPlayer self = mc.player;
        if (self != null && !self.isAlive()) return null; // handled by the death path
        if (cfg.pauseOnScreen && mc.gui.screen() != null
            && !(mc.gui.screen() instanceof ChatScreen)
            && !(mc.gui.screen() instanceof DeathScreen)) {
            return "screen open";
        }
        if (gameMode(mc) == GameType.SPECTATOR) return "spectator";
        return null;
    }

    private void enterPause(Minecraft mc, String reason) {
        if (!paused) {
            paused = true;
            ActionApplier.releaseAll(mc);
            if (guard != null) guard.onRespawn();
            RlMinecraftAiClient.LOGGER.info("fight paused ({})", reason);
        }
        pauseReasonLabel = reason;
        targetLabel = "paused: " + reason;
    }

    private void leavePause() {
        if (paused) {
            paused = false;
            pauseReasonLabel = null;
            if (guard != null) guard.onRespawn();
            RlMinecraftAiClient.LOGGER.info("fight resumed");
        }
    }

    private void trackAttacker(LocalPlayer self, ClientLevel world) {
        int hurt = self.hurtTime;
        if (hurt > 0 && prevHurtTime == 0) {
            Player a = null;
            if (self.getLastHurtByMob() instanceof Player p && TargetSelector.targetable(self, p)) {
                a = p;
            }
            if (a == null) a = TargetSelector.nearest(world, self, 6.0);
            if (a != null) lastAttacker = a;
        }
        prevHurtTime = hurt;
        if (lastAttacker != null
            && (!lastAttacker.isAlive() || self.distanceToSqr(lastAttacker) > 40.0 * 40.0)) {
            lastAttacker = null;
        }
    }

    private void trackOutcome(LocalPlayer self, Player target) {
        lastSelfHp = self.getHealth();
        if (target != null) {
            sawEnemy = true;
            lastTarget = target;
            lastEnemyHp = target.getHealth();
            disengageCounter = 0;
            if ("in progress".equals(outcomeReason)) outcome = "unknown";
            return;
        }
        if (!sawEnemy) return;

        boolean killed = lastTarget != null
            && (!lastTarget.isAlive() || (!Double.isNaN(lastEnemyHp) && lastEnemyHp <= 0.5));
        if (killed) {
            RlMinecraftAiClient.LOGGER.info("kill detected -> episode boundary");
            if (mode == Mode.TRAINING && recorder != null) {
                recorder.endEpisode("win", "enemy down", lastSelfHp, 0.0);
            }
            resetEpisodeOutcome();
            lastAttacker = null;
        } else if (++disengageCounter >= cfg.disengageTicks) {
            RlMinecraftAiClient.LOGGER.info("target gone {} ticks -> episode boundary", disengageCounter);
            if (mode == Mode.TRAINING && recorder != null) {
                recorder.endEpisode("unknown", "disengaged", lastSelfHp,
                    Double.isNaN(lastEnemyHp) ? Double.NaN : lastEnemyHp);
            }
            resetEpisodeOutcome();
            lastAttacker = null;
        }
    }

    /** @return true if this tick's processing should stop (control handed back or dead). */
    private boolean handleDeath(Minecraft mc, String reason) {
        RlMinecraftAiClient.LOGGER.info("death detected: {}", reason);
        if (fightThroughDeath) {
            if (mode == Mode.TRAINING && recorder != null) {
                recorder.endEpisode("loss", reason, 0.0, sawEnemy ? lastEnemyHp : Double.NaN);
            }
            resetEpisodeOutcome();
            lastAttacker = null;
            pendingRearm = true;
            ActionApplier.releaseAll(mc);
            if (mc.player != null) {
                mc.player.sendSystemMessage(Component.literal("§e[rl] died (" + reason
                    + ") - continuing to the next episode. §7/fight stopfightingtoggle to change"));
            }
            return true;
        }
        Consumer<Component> chat = t -> {
            if (mc.player != null) mc.player.sendSystemMessage(t);
        };
        stopInternal(mc, "loss", reason);
        chat.accept(Component.literal("§e[rl] died (" + reason + ") - control handed back. "
            + "§7/fight stopfightingtoggle to fight through deaths"));
        return true;
    }

    private void resetEpisodeOutcome() {
        sawEnemy = false;
        lastEnemyHp = Double.NaN;
        lastTarget = null;
        outcome = "unknown";
        outcomeReason = "in progress";
        disengageCounter = 0;
        // Every call site of this method is an episode boundary (kill,
        // death, disengage, dimension change) - the same point the sim
        // zeros a recurrent policy's LSTM state during training. A no-op
        // for the default non-recurrent policy.
        if (inference != null) inference.resetLstmState();
    }

    private void stopInternal(Minecraft mc, String episodeOutcome, String episodeReason) {
        mode = Mode.IDLE;
        ActionApplier.releaseAll(mc);
        if (recorder != null) {
            recorder.endEpisode(episodeOutcome, episodeReason, lastSelfHp,
                sawEnemy ? lastEnemyHp : Double.NaN);
            recorder = null;
        }
        if (inference != null) inference.reset();
        guard = null;
        deathWatch = null;
        lock.passive();
        bowDrawTicks = 0;
        ticksSinceSwap = 99;
        lastSelectedSlot = -1;
        lastSelfSeen = null;
        lastDim = null;
        prevHurtTime = 0;
        pendingRearm = false;
        paused = false;
        pauseReasonLabel = null;
        lastAttacker = null;
        target = null;
        hits.reset();
        targetLabel = null;
        resetEpisodeOutcome();
    }

    private double resolveSensitivity(Minecraft mc) {
        if (cfg.mouseSensitivity >= 0.0) return cfg.mouseSensitivity;
        try {
            return mc.options.sensitivity().get();
        } catch (Exception e) {
            return 0.5;
        }
    }

    private GameType gameMode(Minecraft mc) {
        return mc.gameMode != null ? mc.gameMode.getPlayerMode() : GameType.DEFAULT_MODE;
    }

    private static String serverTag(Minecraft mc) {
        if (mc.isLocalServer()) return "singleplayer";
        ServerData s = mc.getCurrentServer();
        return s != null && s.ip != null && !s.ip.isBlank() ? s.ip : "unknown";
    }

    private void fetchSpecAsync() {
        InferenceClient client = this.inference;
        Thread t = new Thread(() -> {
            try {
                Spec fetched = client.fetchSpec();
                if (client == this.inference) {
                    this.spec = fetched;
                    RlMinecraftAiClient.LOGGER.info("loaded spec from server (max_hp={}, arena_radius={})",
                        fetched.maxHp, fetched.arenaRadius);
                }
            } catch (Exception e) {
                RlMinecraftAiClient.LOGGER.warn("could not fetch /spec ({}), using sim defaults",
                    e.getMessage());
            }
        }, "rl-spec-fetch");
        t.setDaemon(true);
        t.start();
    }
}
