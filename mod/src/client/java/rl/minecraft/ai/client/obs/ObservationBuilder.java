package rl.minecraft.ai.client.obs;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import rl.minecraft.ai.client.combat.KitItem;
import rl.minecraft.ai.client.net.Spec;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.resources.Identifier;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.effect.MobEffect;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.boss.enderdragon.EndCrystal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.projectile.arrow.AbstractArrow;
import net.minecraft.world.entity.projectile.hurtingprojectile.windcharge.WindCharge;
import net.minecraft.world.entity.projectile.throwableitemprojectile.ThrownEnderpearl;
import net.minecraft.world.entity.projectile.throwableitemprojectile.ThrownSplashPotion;
import net.minecraft.world.item.CrossbowItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.RespawnAnchorBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;

/**
 * Builds the exact observation dict the policy was trained on, straight from
 * live client state. This is a Java port of
 * {@code azalea-bot/azalea_bot/src/main.rs::build_observation} (which in turn
 * mirrors {@code training/sim/src/observation.rs}); keep the three in sync.
 *
 * <p>Fields the real protocol doesn't hand a client as one ready value are
 * reconstructed by the caller and passed in ({@code bowDraw},
 * {@code swapLockout}); {@code shield_disabled} and {@code mining} are read
 * straight off client-local vanilla state (the item-cooldown manager and the
 * interaction manager's own mining flag - no packet tracking needed, unlike
 * {@code azalea_bot}'s headless {@code tracker.rs}). Fields a live world has no
 * equivalent for ({@code dist_from_center}, {@code time_left}, the absolute
 * ground height) get a fixed value from inside the trained range.
 */
public final class ObservationBuilder {
    private static final Identifier SPRINT_BONUS = Identifier.withDefaultNamespace("sprinting");
    private static final ItemStack SHIELD_PROBE = new ItemStack(Items.SHIELD);
    private static final ItemStack HEAD_PROBE = new ItemStack(Items.PLAYER_HEAD);
    private static final ItemStack PEARL_PROBE = new ItemStack(Items.ENDER_PEARL);
    private static final ItemStack WIND_CHARGE_PROBE = new ItemStack(Items.WIND_CHARGE);

    /** A live server has no arena centre; this is a typical mid-arena value from training. */
    private static final double NEUTRAL_DIST_FROM_CENTER = 0.5;
    /** The sim's {@code hurt_time_left} is the 20-tick invulnerability window, not the 10-tick red flash. */
    private static final double HURT_WINDOW_TICKS = 20.0;
    // The sim's velocity convention (sim/src/physics.rs): horizontal speed after
    // friction; vertical speed as last moved; getDeltaMovement() is a gravity step ahead.
    private static final double GROUND_DRAG = 0.6 * 0.91;
    private static final double AIR_DRAG = 0.91;
    private static final double Y_DRAG = 0.98;
    private static final double GRAVITY = 0.08;
    /** A jump longer than this in one tick is a teleport, not movement. */
    private static final double TELEPORT_BLOCKS = 4.0;

    private ObservationBuilder() {}

    /** Sim look convention == Minecraft's, only radians vs degrees. */
    private static double simYaw(float mcYawDeg) {
        return Math.toRadians(mcYawDeg);
    }

    public static JsonObject build(Minecraft client, LocalPlayer self, ClientLevel world, Spec spec,
                                   double bowDraw, double swapLockout) {
        JsonObject o = new JsonObject();

        Vec3 pos = self.position();
        Vec3 vel = self.getDeltaMovement();
        double yaw = simYaw(self.getYRot());
        double pitch = Math.toRadians(self.getXRot());
        double sinY = Math.sin(yaw);
        double cosY = Math.cos(yaw);

        // --- self scalars ---
        o.addProperty("self_hp", self.getHealth());
        double[] selfVel = rot(vel.x, vel.z, sinY, cosY);
        o.addProperty("self_vel_x", selfVel[0]);
        o.addProperty("self_vel_y", self.onGround() ? 0.0 : vel.y / Y_DRAG + GRAVITY);
        o.addProperty("self_vel_z", selfVel[1]);
        o.addProperty("self_yaw", yaw);
        o.addProperty("self_pitch", pitch);
        o.addProperty("self_on_ground", self.onGround());
        o.addProperty("self_attack_cooldown", clamp01(self.getAttackStrengthScale(0.0f)));
        o.addProperty("self_ping_ms", pingMs(self));
        boolean usingItem = self.isUsingItem();
        KitItem held = KitItem.of(self.getMainHandItem());
        o.addProperty("self_shield", usingItem && held.isShieldish() ? 1.0 : 0.0);

        o.addProperty("self_dist_from_center", NEUTRAL_DIST_FROM_CENTER);

        double selfGround = surfaceY(world, pos.x, pos.z, pos.y);
        // sim convention: forward = (-sin, cos), right = (cos, sin); sample 1 block out.
        double groundFwd = surfaceY(world, pos.x - sinY, pos.z + cosY, pos.y);
        double groundRight = surfaceY(world, pos.x + cosY, pos.z + sinY, pos.y);
        o.addProperty("self_ground_height", 0.0); // heights are relative to our own ground
        o.addProperty("self_slope_forward", groundFwd - selfGround);
        o.addProperty("self_slope_right", groundRight - selfGround);

        o.addProperty("self_hurt", clamp01(self.damageCooldownTime / HURT_WINDOW_TICKS));
        o.addProperty("self_held", KitItem.of(self.getMainHandItem()).ordinal());
        o.addProperty("self_absorption", self.getAbsorptionAmount());
        o.addProperty("self_eating", usingItem && (held.isFood() || held.isSplashPotion()) ? 1.0 : 0.0);
        o.addProperty("self_bow_draw", clamp01(bowDraw));
        o.addProperty("self_burning", self.isOnFire() ? 1.0 : 0.0);
        o.addProperty("self_shield_disabled", clamp01(self.getCooldowns().getCooldownPercent(SHIELD_PROBE, 0.0f)));
        o.addProperty("self_swap_lockout", clamp01(swapLockout));
        o.addProperty("self_mining", client.gameMode != null && client.gameMode.isDestroying() ? 1.0 : 0.0);
        // The server takes the sprint's speed bonus away after a sprint hit, and only
        // a new sprint (a W-tap) brings it back.
        o.addProperty("self_sprint_ready",
            self.getAttribute(Attributes.MOVEMENT_SPEED).hasModifier(SPRINT_BONUS) ? 1.0 : 0.0);
        o.addProperty("self_sneaking", self.isShiftKeyDown() ? 1.0 : 0.0);
        o.addProperty("self_food", self.getFoodData().getFoodLevel());

        ItemStack main = self.getMainHandItem();
        ItemStack off = self.getOffhandItem();
        o.addProperty("self_offhand", KitItem.of(off).ordinal());
        o.addProperty("self_fall_distance", self.fallDistance);
        o.addProperty("self_pearl_cooldown", self.getCooldowns().getCooldownPercent(PEARL_PROBE, 0.0f));
        o.addProperty("self_wind_cooldown", self.getCooldowns().getCooldownPercent(WIND_CHARGE_PROBE, 0.0f));
        o.addProperty("self_crossbow_loaded", CrossbowItem.isCharged(main) || CrossbowItem.isCharged(off) ? 1.0 : 0.0);
        o.addProperty("self_elytra", self.getItemBySlot(EquipmentSlot.CHEST).is(Items.ELYTRA) ? 1.0 : 0.0);
        o.addProperty("self_head_cooldown", self.getCooldowns().getCooldownPercent(HEAD_PROBE, 0.0f));
        o.addProperty("self_gliding", self.isFallFlying() ? 1.0 : 0.0);

        // self_effects: one entry per effects.rs::Effect, in that order;
        // amplifier + 1 while active, else 0. The two instant effects never
        // persist, so they're always 0.
        JsonArray eff = new JsonArray();
        eff.add(effLevel(self, MobEffects.SPEED));
        eff.add(effLevel(self, MobEffects.SLOWNESS));
        eff.add(effLevel(self, MobEffects.STRENGTH));
        eff.add(effLevel(self, MobEffects.WEAKNESS));
        eff.add(effLevel(self, MobEffects.REGENERATION));
        eff.add(effLevel(self, MobEffects.POISON));
        eff.add(0.0); // instant_health
        eff.add(0.0); // instant_damage
        eff.add(effLevel(self, MobEffects.FIRE_RESISTANCE));
        eff.add(effLevel(self, MobEffects.SLOW_FALLING));
        o.add("self_effects", eff);

        // --- inventory counts + hotbar layout + arrows + selected slot ---
        int hotbarSlots = spec.hotbarSlots;
        double[] counts = new double[KitItem.COUNT];
        int arrows = 0;
        for (int i = 0; i < self.getInventory().getContainerSize(); i++) {
            ItemStack st = self.getInventory().getItem(i);
            if (st.isEmpty()) continue;
            if (KitItem.isArrow(st)) arrows += st.getCount();
            KitItem it = KitItem.of(st);
            if (it != KitItem.EMPTY) counts[it.ordinal() - 1] += st.getCount();
        }
        JsonArray inv = new JsonArray();
        for (double c : counts) inv.add(c);
        o.add("inventory", inv);

        int selected = self.getInventory().getSelectedSlot();
        JsonArray hotbar = new JsonArray();
        for (int i = 0; i < hotbarSlots; i++) {
            hotbar.add(KitItem.of(self.getInventory().getItem(i)).ordinal());
        }
        o.add("hotbar", hotbar);
        o.addProperty("self_arrows", arrows);
        o.addProperty("self_slot", Math.min(selected, hotbarSlots - 1));

        // --- other players, nearest first, split friend/foe ---
        List<Player> others = new ArrayList<>();
        for (Player p : world.players()) {
            if (p == self || !p.isAlive() || p.isSpectator()) continue;
            others.add(p);
        }
        others.sort(Comparator.comparingDouble(self::distanceToSqr));

        JsonArray enemies = new JsonArray();
        JsonArray teammates = new JsonArray();
        int nEnemies = 0, nTeammates = 0;
        for (Player p : others) {
            boolean ally = self.isAlliedTo(p);
            if (ally && nTeammates >= spec.maxObservedTeammates) continue;
            if (!ally && nEnemies >= spec.maxObservedEnemies) continue;
            JsonObject row = otherRow(p, self, world, sinY, cosY, selfGround, spec.terrainMaxAmplitude);
            if (ally) { teammates.add(row); nTeammates++; }
            else { enemies.add(row); nEnemies++; }
        }
        padPresentRows(enemies, spec.maxObservedEnemies);
        padPresentRows(teammates, spec.maxObservedTeammates);
        o.add("enemies", enemies);
        o.add("teammates", teammates);

        // --- nearest projectiles and end crystals ---
        List<Entity> flying = new ArrayList<>();
        List<Entity> crystals = new ArrayList<>();
        for (Entity e : world.entitiesForRendering()) {
            if (!e.isAlive()) continue;
            if (projectileKind(e) > 0) flying.add(e);
            if (e instanceof EndCrystal) crystals.add(e);
        }
        flying.sort(Comparator.comparingDouble(self::distanceToSqr));
        crystals.sort(Comparator.comparingDouble(self::distanceToSqr));
        JsonArray projectiles = new JsonArray();
        for (Entity e : flying.subList(0, Math.min(flying.size(), spec.maxObservedProjectiles))) {
            JsonObject row = relativeRow(e, pos, sinY, cosY);
            double[] rv = rot(e.getDeltaMovement().x, e.getDeltaMovement().z, sinY, cosY);
            row.addProperty("vel_x", rv[0]);
            row.addProperty("vel_y", e.getDeltaMovement().y);
            row.addProperty("vel_z", rv[1]);
            row.addProperty("kind", projectileKind(e));
            projectiles.add(row);
        }
        padPresentRows(projectiles, spec.maxObservedProjectiles);
        o.add("projectiles", projectiles);
        JsonArray crystalRows = new JsonArray();
        for (Entity e : crystals.subList(0, Math.min(crystals.size(), spec.maxObservedCrystals))) {
            crystalRows.add(relativeRow(e, pos, sinY, cosY));
        }
        padPresentRows(crystalRows, spec.maxObservedCrystals);
        o.add("crystals", crystalRows);

        // --- yaw-rotated block-column grid ---
        o.add("block_view", blockColumnView(world, pos, sinY, cosY, spec.blockViewSize,
            spec.terrainMaxAmplitude));

        o.addProperty("time_left", spec.matchTimeSeconds); // no match clock on a live server
        o.addProperty("enemies_alive", nEnemies);
        o.addProperty("teammates_alive", nTeammates);
        return o;
    }

    private static JsonObject otherRow(Player p, Player self, ClientLevel world,
                                       double sinY, double cosY, double selfGround, double maxAmp) {
        double[] rel = rot(p.getX() - self.getX(), p.getZ() - self.getZ(), sinY, cosY);
        KitItem main = KitItem.of(p.getMainHandItem());
        boolean using = p.isUsingItem();
        // The server only sends another player's velocity on knockback, so measure
        // how far they moved last tick and apply the friction the sim's value has.
        double drag = p.onGround() ? GROUND_DRAG : AIR_DRAG;
        double movedX = p.getX() - p.xo;
        double movedY = p.getY() - p.yo;
        double movedZ = p.getZ() - p.zo;
        if (movedX * movedX + movedY * movedY + movedZ * movedZ > TELEPORT_BLOCKS * TELEPORT_BLOCKS) {
            movedX = movedY = movedZ = 0.0;
        }
        double[] rv = rot(movedX * drag, movedZ * drag, sinY, cosY);
        JsonObject r = new JsonObject();
        r.addProperty("present", 1.0);
        r.addProperty("hp", p.getHealth() + p.getAbsorptionAmount());
        r.addProperty("rel_x", rel[0]);
        r.addProperty("rel_y", p.getY() - self.getY());
        r.addProperty("rel_z", rel[1]);
        r.addProperty("vel_x", rv[0]);
        r.addProperty("vel_y", p.onGround() ? 0.0 : movedY);
        r.addProperty("vel_z", rv[1]);
        r.addProperty("ground_height", Math.clamp(
            surfaceY(world, p.getX(), p.getZ(), p.getY()) - selfGround, -maxAmp, maxAmp));
        r.addProperty("blocking", using && (main == KitItem.EMPTY || main.isShieldish()) ? 1.0 : 0.0);
        r.addProperty("eating", using && main.isFood() ? 1.0 : 0.0);
        r.addProperty("held_ranged", main.isRanged() ? 1.0 : 0.0);
        r.addProperty("sneaking", p.isShiftKeyDown() ? 1.0 : 0.0);
        r.addProperty("hurt", clamp01(p.damageCooldownTime / HURT_WINDOW_TICKS));
        r.addProperty("held_mace", main.isMace() ? 1.0 : 0.0);
        r.addProperty("held_spear", main == KitItem.SPEAR ? 1.0 : 0.0);
        r.addProperty("held_explosive", main.isExplosive() ? 1.0 : 0.0);
        r.addProperty("totem", main == KitItem.TOTEM || KitItem.of(p.getOffhandItem()) == KitItem.TOTEM ? 1.0 : 0.0);
        r.addProperty("gliding", p.isFallFlying() ? 1.0 : 0.0);
        return r;
    }

    /** The sim's {@code ProjectileKind} id, or 0 for anything else. */
    private static int projectileKind(Entity e) {
        if (e instanceof AbstractArrow) return 1;
        if (e instanceof ThrownSplashPotion) return 2;
        if (e instanceof ThrownEnderpearl) return 3;
        return e instanceof WindCharge ? 4 : 0;
    }

    private static JsonObject relativeRow(Entity e, Vec3 pos, double sinY, double cosY) {
        double[] rel = rot(e.getX() - pos.x, e.getZ() - pos.z, sinY, cosY);
        JsonObject row = new JsonObject();
        row.addProperty("present", 1.0);
        row.addProperty("rel_x", rel[0]);
        row.addProperty("rel_y", e.getY() - pos.y);
        row.addProperty("rel_z", rel[1]);
        return row;
    }

    private static void padPresentRows(JsonArray arr, int target) {
        while (arr.size() < target) {
            JsonObject r = new JsonObject();
            r.addProperty("present", 0.0);
            arr.add(r);
        }
    }

    /** World vector -> yaw frame {along right, along forward}; right=(cos,sin), forward=(-sin,cos),
     *  so something dead ahead is (0, +) at every yaw. Mirrors the sim's observation.rs. */
    private static double[] rot(double dx, double dz, double sinY, double cosY) {
        return new double[] { dx * cosY + dz * sinY, dz * cosY - dx * sinY };
    }

    /** y of the topmost full-collision block at/below {@code feetY} near (x,z). */
    private static double surfaceY(ClientLevel world, double x, double z, double feetY) {
        int bx = Mth.floor(x);
        int bz = Mth.floor(z);
        int fy = Mth.floor(feetY);
        BlockPos.MutableBlockPos m = new BlockPos.MutableBlockPos();
        for (int y = fy + 4; y >= fy - 8; y--) {
            m.set(bx, y, bz);
            BlockState bs = world.getBlockState(m);
            if (Block.isShapeFullBlock(bs.getCollisionShape(world, m))) {
                return y + 1;
            }
        }
        return fy - 8;
    }

    private static JsonArray blockColumnView(ClientLevel world, Vec3 pos, double sinY, double cosY,
                                             int size, double maxAmp) {
        JsonArray out = new JsonArray();
        if (size == 0) return out;
        int half = size / 2;
        double invAmp = 1.0 / Math.max(maxAmp, 1e-3);
        int feetY = Mth.floor(pos.y);
        BlockPos.MutableBlockPos m = new BlockPos.MutableBlockPos();
        for (int row = 0; row < size; row++) {
            for (int col = 0; col < size; col++) {
                double ox = col - half;
                double oz = row - half;
                double wx = pos.x + ox * cosY - oz * sinY;
                double wz = pos.z + ox * sinY + oz * cosY;
                int bx = Mth.floor(wx);
                int bz = Mth.floor(wz);

                int surfaceY = feetY - 8;
                for (int y = feetY + 4; y >= feetY - 8; y--) {
                    m.set(bx, y, bz);
                    if (Block.isShapeFullBlock(world.getBlockState(m).getCollisionShape(world, m))) {
                        surfaceY = y + 1;
                        break;
                    }
                }
                m.set(bx, surfaceY - 1, bz);
                BlockState top = world.getBlockState(m);
                double anchor = top.is(Blocks.RESPAWN_ANCHOR)
                    ? (top.getValue(RespawnAnchorBlock.CHARGE) + 1) / 5.0 : 0.0;
                double water = 0, lava = 0, cobweb = 0;
                for (int y = feetY - 1; y <= feetY + 3; y++) {
                    m.set(bx, y, bz);
                    var fluid = world.getFluidState(m);
                    if (fluid.is(FluidTags.WATER)) water = 1;
                    if (fluid.is(FluidTags.LAVA)) lava = 1;
                    if (world.getBlockState(m).is(Blocks.COBWEB)) cobweb = 1;
                }
                double topRel = Math.clamp((surfaceY - pos.y) * invAmp, -3.0, 3.0);
                JsonObject c = new JsonObject();
                c.addProperty("top_rel", topRel);
                c.addProperty("water", water);
                c.addProperty("lava", lava);
                c.addProperty("cobweb", cobweb);
                c.addProperty("obsidian", top.is(Blocks.OBSIDIAN) ? 1.0 : 0.0);
                c.addProperty("anchor", anchor);
                out.add(c);
            }
        }
        return out;
    }

    private static double pingMs(LocalPlayer self) {
        try {
            var entry = self.connection.getPlayerInfo(self.getUUID());
            return entry != null ? Math.max(0, entry.getLatency()) : 0.0;
        } catch (RuntimeException e) {
            return 0.0;
        }
    }

    private static double clamp01(double v) {
        return Math.clamp(v, 0.0, 1.0);
    }

    /** {@code amplifier + 1} if {@code effect} is active on the player, else 0. */
    private static double effLevel(LocalPlayer self, Holder<MobEffect> effect) {
        MobEffectInstance i = self.getEffect(effect);
        return i == null ? 0.0 : i.getAmplifier() + 1.0;
    }
}
