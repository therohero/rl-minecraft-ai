"""Exports a training checkpoint into a self-contained artifact that can be
loaded outside this repo (e.g. by azalea-bot/inference_server.py) to play
live against the trained bot.

Produces, in --out-dir:
  policy.pt      - TorchScript module. For an MLP checkpoint (the default),
                   `forward(obs: Tensor[N, OBS_DIM]) -> (cont_mean, cont_std,
                   binary_probs, slot_probs)`. For an `--lstm` checkpoint,
                   `forward(obs: Tensor[1, OBS_DIM], h: Tensor[1, 1,
                   lstm_hidden], c: Tensor[1, 1, lstm_hidden]) -> (cont_mean,
                   cont_std, binary_probs, slot_probs, h_out, c_out)` - the
                   caller (the live bridge) owns and carries `(h, c)` between
                   ticks; see spec.json's `arch.lstm_hidden` and
                   azalea-bot/inference_server.py's `lstm_state` request/
                   response field. `cont_mean` is the raw pre-tanh continuous
                   action mean and `cont_std` its learned per-dim std - the
                   inference server tanh-squashes the mean for deterministic
                   play, or samples `tanh(mean + std * randn)` when run with
                   `--sample` so a live duel can use the trained policy's
                   full distribution instead of only its mode.
  spec.json      - obs/action field order + constants, so any downstream
                   consumer (even a non-Python bot) knows how to build the
                   observation vector and interpret the action output.

Usage:
    python export_model.py --checkpoint ../checkpoints/latest.pt --out-dir ../../azalea-bot/model
"""

import argparse
import json
import os
import warnings
import zipfile

import torch
import torch.nn as nn

import features
from features import CONTINUOUS_ACTION_DIM, BINARY_ACTION_DIM
from logging_setup import get_logger
from ppo_agent import ActorCritic

log = get_logger(__name__)


class InferencePolicy(nn.Module):
    """Thin wrapper exposing exactly what a live bot needs: the raw
    continuous-action mean and its learned std, the binary-action
    probabilities, and the held-item softmax probabilities. The value head
    and all training-only machinery are dropped. The inference server either
    takes the deterministic mode (tanh(mean), prob > threshold, argmax slot)
    or samples from these distributions - see `azalea-bot/inference_server.py
    --sample`.
    """

    def __init__(self, actor_critic: ActorCritic):
        super().__init__()
        self.actor_critic = actor_critic

    def forward(self, obs: torch.Tensor):
        mean, log_std, binary_logits, slot_logits, _value, _hidden = self.actor_critic.forward(obs)
        cont_std = log_std.exp()
        binary_probs = torch.sigmoid(binary_logits)
        slot_probs = torch.softmax(slot_logits, dim=-1)
        return mean, cont_std, binary_probs, slot_probs


class InferenceRecurrentPolicy(nn.Module):
    """Same as `InferencePolicy`, but for an `--lstm` checkpoint: the traced
    module is otherwise stateless between calls, so the caller passes in the
    LSTM `(h, c)` state from the previous tick and gets the updated state
    back to carry into the next one - one persistent `(h, c)` per live bot,
    zeroed at episode/match start (see azalea_bot's `Event::Death` handler
    and the mod's fight-start reset).
    """

    def __init__(self, actor_critic: ActorCritic):
        super().__init__()
        self.actor_critic = actor_critic

    def forward(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        mean, log_std, binary_logits, slot_logits, _value, new_hidden = self.actor_critic.forward(
            obs, (h, c)
        )
        cont_std = log_std.exp()
        binary_probs = torch.sigmoid(binary_logits)
        slot_probs = torch.softmax(slot_logits, dim=-1)
        new_h, new_c = new_hidden
        return mean, cont_std, binary_probs, slot_probs, new_h, new_c


def strip_debug_info(path: str) -> None:
    """Drop the source locations TorchScript stores in a saved module. They hold
    the absolute paths of this machine, user name included, and a published
    policy.pt would show them. Loading and running don't need them."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as dst:
        for name in src.namelist():
            if not name.endswith(".debug_pkl"):
                dst.writestr(name, src.read(name))
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="../../azalea-bot/model")
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        log.error("checkpoint not found: %s", args.checkpoint)
        raise FileNotFoundError(args.checkpoint)

    os.makedirs(args.out_dir, exist_ok=True)

    log.info("loading checkpoint: %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    features.require_current_obs(ckpt, os.path.basename(args.checkpoint))
    frame_stack = ckpt.get("frame_stack", 1)
    lstm_hidden = (ckpt.get("arch") or {}).get("lstm_hidden", 0)
    if frame_stack != 1 and lstm_hidden:
        # Combining both is allowed by train.py but neither live bridge has ever
        # exercised the combination (frame-stacking's history AND a carried
        # recurrent state at once); refuse until someone actually needs it
        # rather than shipping an untested interaction.
        raise SystemExit(
            f"this checkpoint combines --frame-stack {frame_stack} with --lstm (lstm_hidden="
            f"{lstm_hidden}) - exporting that combination isn't supported yet (untested live "
            "interaction between the two). Train with only one of the two for a deployable policy."
        )

    # Restore the exact sim-side normalization constants and trunk shape this
    # checkpoint was trained with, so the exported policy + spec.json match.
    sim_constants = ckpt.get("sim_constants", {})
    features.configure(**sim_constants)
    arch = ckpt.get("arch", {})
    obs_dim = ckpt.get("obs_dim", features.OBS_DIM)
    if obs_dim != features.OBS_DIM:
        log.warning(
            "checkpoint obs_dim=%d but current features.py + sim_constants compute %d - "
            "exporting at the checkpoint's size",
            obs_dim,
            features.OBS_DIM,
        )

    model = ActorCritic(
        obs_dim,
        hidden_size=arch.get("hidden_size", 256),
        num_layers=arch.get("num_layers", 2),
        slot_dim=arch.get("slot_dim", features.HOTBAR_ACTION_DIM),
        lstm_hidden=arch.get("lstm_hidden", 0),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if lstm_hidden:
        wrapped = InferenceRecurrentPolicy(model)
        example_input = (
            torch.zeros(1, obs_dim),
            torch.zeros(1, 1, lstm_hidden),
            torch.zeros(1, 1, lstm_hidden),
        )
    else:
        wrapped = InferencePolicy(model)
        example_input = torch.zeros(1, obs_dim)

    # TorchScript is deprecated in recent torch in favour of torch.export, but
    # its on-disk format is far more stable *across* torch versions - which is
    # exactly what this artifact needs (it's loaded by azalea-bot, possibly on
    # a different machine / torch build, possibly months later). torch.export's
    # `.pt2` serialization makes no such cross-version guarantee yet. Revisit
    # when it does. The policy is a plain feed-forward net (Linear/Tanh/
    # sigmoid/softmax [/ LSTM]), so a trace is exact.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"`torch\.jit\..*` is deprecated")
        scripted = torch.jit.trace(wrapped, example_input)
        policy_path = os.path.join(args.out_dir, "policy.pt")
        scripted.save(policy_path)
    strip_debug_info(policy_path)

    c = features.active_constants()
    sim_config = ckpt.get("sim_config") or {}
    _combat = sim_config.get("combat") or {}
    self_fields = [
        "self_hp (/max_hp)", "self_vel_x", "self_vel_y", "self_vel_z",
        "sin(self_yaw)", "cos(self_yaw)", "sin(self_pitch)", "cos(self_pitch)",
        "self_on_ground (0/1)", "self_attack_cooldown", "self_ping_ms (/max_ping_ms)",
        "self_shield (0..1)", "self_dist_from_center (/arena_radius)",
        "self_ground_height (/terrain_max_amplitude)",
        "self_slope_forward (/terrain_max_amplitude)",
        "self_slope_right (/terrain_max_amplitude)", "self_hurt (0..1)",
        "self_held (/16)", "self_absorption (/max_hp)", "self_eating (0..1)",
        "self_bow_draw (0..1)", "self_burning (0/1)", "self_shield_disabled (0..1)",
        "self_arrows (/16)", "self_slot (/ (HOTBAR_SLOTS-1))", "self_swap_lockout (0..1)",
        "self_food (/20)", "self_sneaking (0/1)", "self_mining (0..1)",
        "self_sprint_ready (0/1)", "self_offhand (/16)", "self_fall_distance (/10)",
        "self_pearl_cooldown (0..1)", "self_wind_cooldown (0..1)", "self_spear_charge (0..1)",
        "self_crossbow_loaded (0/1)", "self_elytra (0/1)", "self_gliding (0/1)",
        "self_head_cooldown (0..1)",
    ]
    # The `self_effects` block (WIRE_VERSION 9), one float per effects.rs::Effect
    # in enum order: `(amplifier + 1) / 4` while active, else 0.
    effect_fields = [
        f"self_effect.{e} (amp+1 /4)" for e in (
            "speed", "slowness", "strength", "weakness", "regeneration",
            "poison", "instant_health", "instant_damage", "fire_resistance", "slow_falling",
        )
    ]
    other_fields = [
        "present (0/1)", "hp+absorption (/max_hp)", "rel_x", "rel_y", "rel_z",
        "vel_x", "vel_y", "vel_z", "ground_height (/terrain_max_amplitude)",
        "blocking (0..1)", "eating (0/1)", "held_ranged (0/1)", "sneaking (0/1)", "hurt (0..1)",
        "held_mace (0/1)", "held_spear (0/1)", "held_explosive (0/1)", "totem (0/1)", "gliding (0/1)",
    ]
    # The `inventory` block: per-item counts for item ids 1..ITEM_COUNT-1
    # (id 0 = empty is not stored), mirroring sim/src/kit.rs::Item order.
    inv_items = [
        "sword", "axe", "pickaxe", "bow", "crossbow", "planks", "cobweb",
        "water_bucket", "lava_bucket", "golden_apple", "golden_head",
        "splash_healing", "splash_harming", "splash_poison", "splash_speed", "splash_strength",
        "splash_fire_resistance", "mace", "breach_mace", "spear", "wind_charge", "ender_pearl",
        "totem", "end_crystal", "obsidian", "respawn_anchor", "glowstone", "steak", "shield",
        "elytra", "firework_rocket", "knockback_sword",
        "splash_regeneration",
    ]
    proj_fields = ["present (0/1)", "rel_x", "rel_y", "rel_z", "vel_x", "vel_y", "vel_z", "kind (/4)"]
    crystal_fields = ["present (0/1)", "rel_x", "rel_y", "rel_z"]
    col_fields = ["top_rel (/terrain_max_amplitude)", "water (0/1)", "lava (0/1)", "cobweb (0/1)"]
    if c.max_observed_crystals:
        col_fields += ["obsidian (0/1)", "anchor ((charge+1)/5)"]
    # The kit's physical hotbar layout (slot -> item), mirroring
    # sim/src/kit.rs::loadout. The live bot maps a policy slot choice
    # straight onto the real hotbar key.
    hotbar_layouts = {
        "sword": ["sword"] + ["empty"] * 8,
        "axe": ["sword", "axe", "bow", "crossbow"] + ["empty"] * 5,
        "uhc": [
            "sword", "axe", "golden_head", "golden_apple", "water_bucket",
            "lava_bucket", "crossbow", "planks", "cobweb",
        ],
        "pot": [
            "sword", "splash_healing", "splash_strength", "splash_speed", "splash_regeneration", "steak",
            "splash_healing", "splash_healing", "splash_healing",
        ],
        "nethop": [
            "knockback_sword", "splash_healing", "splash_healing", "splash_healing", "splash_healing",
            "totem", "splash_speed", "splash_strength", "splash_healing",
        ],
        "smp": [
            "sword", "golden_apple", "ender_pearl", "axe", "knockback_sword", "splash_strength",
            "splash_speed", "splash_fire_resistance", "totem",
        ],
        "mace": [
            "sword", "axe", "ender_pearl", "golden_apple", "wind_charge", "elytra", "mace", "breach_mace", "shield",
        ],
        "spear": [
            "ender_pearl", "sword", "axe", "steak", "wind_charge", "golden_apple", "spear", "mace", "shield",
        ],
        "vanilla": [
            "knockback_sword", "golden_apple", "shield", "obsidian", "end_crystal", "respawn_anchor",
            "glowstone", "ender_pearl", "totem",
        ],
    }
    hotbar_layout = hotbar_layouts.get(sim_config.get("kit") or "sword", hotbar_layouts["sword"])

    obs_field_order = list(self_fields)
    obs_field_order += effect_fields
    obs_field_order += [f"inventory.{it} (count/16)" for it in inv_items]
    obs_field_order += [f"hotbar.slot{k} (item_id/16)" for k in range(features.HOTBAR_SLOTS)]
    obs_field_order += [f"held.{it} (0/1)" for it in ["empty", *inv_items]]
    for k in range(c.max_observed_enemies):
        obs_field_order += [f"enemy{k}.{f}" for f in other_fields]
    for k in range(c.max_observed_teammates):
        obs_field_order += [f"teammate{k}.{f}" for f in other_fields]
    for k in range(c.max_observed_projectiles):
        obs_field_order += [f"projectile{k}.{f}" for f in proj_fields]
    for k in range(c.max_observed_crystals):
        obs_field_order += [f"crystal{k}.{f}" for f in crystal_fields]
    ncols = c.block_view_size * c.block_view_size
    for k in range(ncols):
        obs_field_order += [f"block_col{k}.{f}" for f in col_fields]
    obs_field_order += ["time_left (/match_time_seconds)", "enemies_alive", "teammates_alive"]

    # The field list is hand-maintained here (it carries human-readable names /
    # normalization notes for non-Python consumers); assert it hasn't drifted
    # from the actual policy input width - a mismatch means a wire-layout change
    # landed without updating self_fields / effect_fields / inv_items above.
    # `obs_field_order` always describes one frame; a frame-stacked policy's
    # real input is `frame_stack` copies of it concatenated (newest first -
    # see azalea-bot/README.md's live frame-stacking section).
    if len(obs_field_order) * frame_stack != obs_dim:
        raise SystemExit(
            f"spec obs_field_order has {len(obs_field_order)} entries (x frame_stack={frame_stack} "
            f"= {len(obs_field_order) * frame_stack}) but the policy takes obs_dim={obs_dim} - "
            "update the field lists in export_model.py to match features.py's observation layout"
        )

    spec = {
        "obs_dim": obs_dim,
        "wire_version": features.WIRE_VERSION,
        # Width of one *raw* (pre-normalization) wire **observation** row -
        # `features.WIRE_FLOATS_PER_SLOT` minus the trailing `OBS_EVENT_FLOATS`
        # (reward/damage/won/lost/done) that only exist as the *sim's* own
        # per-step output, not something a live bot has to report as input.
        # Not `obs_dim` either (yaw/pitch are 2 raw floats here vs. 4 sin/cos
        # floats once normalized). Only meaningful for the optional binary
        # `/act` body (frame_stack=1, no LSTM - see azalea-bot/README.md's
        # binary-body section); JSON bodies ignore it entirely.
        "wire_floats_per_slot": features.WIRE_FLOATS_PER_SLOT - features.OBS_EVENT_FLOATS,
        # Live bridges concatenate the last `frame_stack` raw observations
        # (newest first) into the /act request when this is > 1 - see
        # azalea-bot/README.md's live frame-stacking section.
        "frame_stack": frame_stack,
        "obs_field_order": obs_field_order,
        "kit": sim_config.get("kit"),
        "team_size": sim_config.get("team_size"),
        "attribute_swapping": sim_config.get("attribute_swapping"),
        "max_observed_enemies": c.max_observed_enemies,
        "max_observed_teammates": c.max_observed_teammates,
        "max_observed_projectiles": c.max_observed_projectiles,
        "max_observed_crystals": c.max_observed_crystals,
        "block_view_size": c.block_view_size,
        "inventory_items": inv_items,
        "continuous_action_dim": CONTINUOUS_ACTION_DIM,
        "continuous_action_order": ["move_x", "move_z", "yaw_delta", "pitch_delta"],
        "continuous_action_range": [-1.0, 1.0],
        "binary_action_dim": BINARY_ACTION_DIM,
        "binary_action_order": features.BINARY_ACTION_ORDER,
        "binary_action_threshold": 0.5,
        "sampled_buttons": features.SAMPLED_BUTTONS,
        "policy_outputs": (
            ["cont_mean", "cont_std", "binary_probs", "slot_probs", "lstm_h", "lstm_c"]
            if lstm_hidden
            else ["cont_mean", "cont_std", "binary_probs", "slot_probs"]
        ),
        "input_order": sim_config.get("input_order"),
        "hotbar_slots": features.HOTBAR_SLOTS,
        # held_slot action: `0..hotbar_slots` selects a physical slot (press
        # that number key); `hotbar_slots..held_slot_action_dim` hotkeys
        # `item_ids[held_slot - hotbar_slots]` into the selected slot (9 =
        # empty hand). `hotbar_layout` is the kit's starting slot -> item.
        "held_slot_action_dim": model.slot_dim,
        "hotbar_action_dim": model.slot_dim,
        "held_slot_semantics": "0..hotbar_slots select; hotbar_slots.. hotkey item_ids[a-hotbar_slots]",
        "hotbar_layout": hotbar_layout,
        "item_ids": [
            "empty", "sword", "axe", "pickaxe", "bow", "crossbow",
            "planks", "cobweb", "water_bucket", "lava_bucket", "golden_apple", "golden_head",
            "splash_healing", "splash_harming", "splash_poison", "splash_speed", "splash_strength",
        ],
        "yaw_pitch_delta_scale_radians": features.active_constants().max_look_delta,
        # The sim constants this policy trained against - inference_server.py
        # feeds these straight back into features.configure().
        "sim_constants": features.active_constants().__dict__,
        # Combat timing constants the live bot needs to normalise the four
        # observation fields it now derives itself (self_bow_draw,
        # self_swap_lockout, self_hurt, self_shield_disabled) the same way
        # sim/src/observation.rs does. Pulled from the full SimConfig the sim
        # sent in its Hello (stored on the checkpoint as `sim_config`);
        # defaults mirror sim/src/config.rs::CombatConfig::default().
        "combat_constants": {
            "bow_max_draw_seconds": _combat.get("bow_max_draw_seconds", 1.0),
            "swap_lockout_seconds": _combat.get("swap_lockout_seconds", 0.05),
            "axe_shield_disable_seconds": _combat.get("axe_shield_disable_seconds", 5.0),
            "hurt_invulnerability_seconds": _combat.get("hurt_invulnerability_seconds", 1.0),
        },
        "arch": {
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "slot_dim": model.slot_dim,
            "lstm_hidden": model.lstm_hidden,
        },
        "constants": {
            "max_hp": features.active_constants().max_hp,
            "match_time_seconds": features.active_constants().match_time_seconds,
        },
        "source_checkpoint": os.path.basename(args.checkpoint),
        "trained_updates": ckpt.get("update"),
    }
    spec_path = os.path.join(args.out_dir, "spec.json")
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=2)

    log.info("wrote %s", policy_path)
    log.info("wrote %s", spec_path)
    log.info("use azalea-bot/inference_server.py to serve this model to a live bot.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("export failed")
        raise
