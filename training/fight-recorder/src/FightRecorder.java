import io.papermc.paper.event.player.PrePlayerAttackEntityEvent;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import org.bukkit.*;
import org.bukkit.attribute.Attribute;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Player;
import org.bukkit.entity.ThrownPotion;
import org.bukkit.event.*;
import org.bukkit.event.entity.*;
import org.bukkit.event.player.*;
import org.bukkit.inventory.ItemStack;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.util.BoundingBox;
import org.bukkit.util.Vector;

/** Writes everything needed to replay a fight to plugins/FightRecorder/<time>.csv. Line types are in the header. */
public final class FightRecorder extends JavaPlugin implements Listener {
    private static final double RANGE = 40;
    private static final String HEADER = """
        # T,tick,name,x,y,z,yaw,pitch,on_ground,health,absorption,sprinting,keys,gamemode,item,attack_charge,ping,effects,food
        # A,tick,attacker,target,distance,attack_charge,sprinting,falling   (attack arrived; it may still do nothing)
        # H,tick,attacker,victim,damage,critical,cause                      (damage was dealt)
        # P,tick,thrower,potion  (splash potion thrown)    R,tick,name,health,cause  (health given back)
        # S,tick,name  (arm swing)    D,tick,victim,killer    G,tick,name,armour and hands    M,tick,name,message
        """;
    private PrintWriter out;

    @Override public void onEnable() {
        getServer().getPluginManager().registerEvents(this, this);
        getServer().getScheduler().runTaskTimer(this, this::tick, 1, 1);
    }

    @Override public void onDisable() { close(); }

    private void close() { if (out != null) { out.close(); out = null; } }

    private void write(String type, Object... fields) {
        if (out == null) return;
        StringBuilder s = new StringBuilder(type).append(',').append(Bukkit.getCurrentTick());
        for (Object f : fields) s.append(',').append(f);
        out.println(s);
    }

    private static String num(double v) { return String.format(Locale.ROOT, "%.3f", v); }
    private static int bit(boolean b) { return b ? 1 : 0; }

    private void tick() {
        List<Player> near = new ArrayList<>();
        for (Player p : Bukkit.getOnlinePlayers())
            for (Player q : Bukkit.getOnlinePlayers())
                if (p != q && p.getWorld() == q.getWorld() && p.getLocation().distance(q.getLocation()) < RANGE) { near.add(p); break; }
        if (near.isEmpty()) { if (Bukkit.getOnlinePlayers().size() < 2) close(); return; }
        int now = Bukkit.getCurrentTick();
        if (out == null) {
            try {
                Files.createDirectories(getDataFolder().toPath());
                String stamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd_HH-mm-ss"));
                out = new PrintWriter(Files.newBufferedWriter(getDataFolder().toPath().resolve(stamp + ".csv"), StandardCharsets.UTF_8));
                out.print(HEADER);
                getLogger().info("recording to " + stamp + ".csv");
                near.forEach(this::gear);
            } catch (IOException e) { throw new UncheckedIOException(e); }
        }
        for (Player p : near) {
            Location l = p.getLocation();
            Input i = p.getCurrentInput();
            String keys = (i.isForward() ? "W" : "") + (i.isLeft() ? "A" : "") + (i.isBackward() ? "S" : "") + (i.isRight() ? "D" : "")
                + (i.isJump() ? "j" : "") + (i.isSneak() ? "n" : "") + (i.isSprint() ? "r" : "");
            StringJoiner fx = new StringJoiner(" ");
            p.getActivePotionEffects().forEach(e -> fx.add(e.getType().getKey().getKey() + ":" + e.getAmplifier()));
            write("T", p.getName(), num(l.getX()), num(l.getY()), num(l.getZ()), num(l.getYaw()), num(l.getPitch()), bit(((Entity) p).isOnGround()),
                num(p.getHealth()), num(p.getAbsorptionAmount()), bit(p.isSprinting()), keys, p.getGameMode(),
                p.getInventory().getItemInMainHand().getType(), num(p.getAttackCooldown()), p.getPing(), fx, p.getFoodLevel());
        }
        if (now % 200 == 0) near.forEach(this::gear);
        if (now % 20 == 0) out.flush();
    }

    private void gear(Player p) {
        StringJoiner s = new StringJoiner(" ");
        for (ItemStack i : p.getInventory().getArmorContents()) s.add(describe(i));
        s.add(describe(p.getInventory().getItemInMainHand())).add(describe(p.getInventory().getItemInOffHand()));
        write("G", p.getName(), s);
    }

    private static String describe(ItemStack i) {
        if (i == null || i.getType() == Material.AIR) return "-";
        StringBuilder s = new StringBuilder(i.getType().name());
        i.getEnchantments().forEach((e, lvl) -> s.append('+').append(e.getKey().getKey()).append(lvl));
        return s.toString();
    }

    private static double reach(Player p, Entity target) {
        Vector eye = p.getEyeLocation().toVector();
        BoundingBox b = target.getBoundingBox();
        return eye.distance(new Vector(Math.clamp(eye.getX(), b.getMinX(), b.getMaxX()),
            Math.clamp(eye.getY(), b.getMinY(), b.getMaxY()), Math.clamp(eye.getZ(), b.getMinZ(), b.getMaxZ())));
    }

    @EventHandler(priority = EventPriority.MONITOR) public void onAttack(PrePlayerAttackEntityEvent e) {
        Player p = e.getPlayer();
        write("A", p.getName(), e.getAttacked().getName(), num(reach(p, e.getAttacked())), num(p.getAttackCooldown()), bit(p.isSprinting()),
            bit(p.getFallDistance() > 0 && !((Entity) p).isOnGround()));
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true) public void onDamage(EntityDamageEvent e) {
        if (!(e.getEntity() instanceof Player victim)) return;
        boolean hit = e instanceof EntityDamageByEntityEvent;
        write("H", hit ? ((EntityDamageByEntityEvent) e).getDamager().getName() : "-", victim.getName(), num(e.getFinalDamage()),
            bit(hit && ((EntityDamageByEntityEvent) e).isCritical()), e.getCause());
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true) public void onThrow(ProjectileLaunchEvent e) {
        if (e.getEntity() instanceof ThrownPotion t && t.getShooter() instanceof Player p)
            write("P", p.getName(), t.getPotionMeta().getBasePotionType());
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true) public void onHeal(EntityRegainHealthEvent e) {
        if (!(e.getEntity() instanceof Player p)) return;
        double missing = p.getAttribute(Attribute.MAX_HEALTH).getValue() - p.getHealth();
        write("R", p.getName(), num(Math.min(e.getAmount(), missing)), e.getRegainReason());
    }

    @EventHandler(priority = EventPriority.MONITOR) public void onSwing(PlayerAnimationEvent e) { write("S", e.getPlayer().getName()); }

    @EventHandler(priority = EventPriority.MONITOR) public void onDeath(PlayerDeathEvent e) {
        Player k = e.getEntity().getKiller();
        write("D", e.getEntity().getName(), k == null ? "-" : k.getName());
        if (out != null) out.flush();
    }

    @EventHandler public void onMode(PlayerGameModeChangeEvent e) { write("M", e.getPlayer().getName(), "gamemode " + e.getNewGameMode()); }
    @EventHandler public void onRespawn(PlayerRespawnEvent e) { write("M", e.getPlayer().getName(), "respawn"); }
}
