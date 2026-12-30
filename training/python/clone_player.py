"""Turn recorded fights of a person into a policy that plays like them.

Reads the CSV files the FightRecorder plugin writes on a server
(`training/fight-recorder/`) and trains a policy to press the same keys and turn
the same way in the same situation (behavioural cloning). The result is a normal
checkpoint. Put it in a `train.py --pinned-opponents` folder and the bot
practises against that person's playstyle.

    python clone_player.py --player Steve --out steve.pt recordings/*.csv

A few minutes of fights only give a rough copy that is lost in situations the
person never was in. Only what a fight on flat ground tells the player is used
(own movement, health, attack charge, and where the enemy is and moves); all
other inputs are cut off, so terrain the recordings never showed can't confuse it.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import features
from logging_setup import get_logger
from opponents import enemy0_offset
from ppo_agent import ActorCritic

log = get_logger(__name__)

KEY_THRESHOLD = 0.25  # an input past this is a pressed key (sim `movement_keys`)
HURT_TICKS = 20  # the sim's hurt_invulnerability_seconds
GROUND_DRAG, AIR_DRAG = 0.6 * 0.91, 0.91  # sim physics.rs, as in the live bot
MOVE_STD = 0.15  # spread of the movement inputs: small enough that "no key" can be a sure thing
MAX_STEP = 1.5  # blocks per tick; anything faster is a respawn or a teleport
MIN_SPREAD = 0.05  # inputs that hardly vary in the recordings aren't blown up beyond this
# Processed observation columns the copy may use: own hp, velocity, sin(pitch), on
# ground, attack charge, hurt; the enemy's hp, position and velocity.
OWN_COLUMNS = [0, 1, 2, 3, 6, 8, 9, 16]
ENEMY_COLUMNS = range(1, 8)
# `T` lines: T,tick,name,x,y,z,yaw,pitch,on_ground,health,absorption,sprinting,keys,gamemode,item,attack_charge,...
_T_FIELDS = 16


def used_columns() -> list[int]:
    return OWN_COLUMNS + [enemy0_offset() + c for c in ENEMY_COLUMNS]


def read_recording(path: str):
    """`(states, swings, hits)`: `states[tick][name]`, and the ticks at which
    each player swung and was hit."""
    states, swings, hits = defaultdict(dict), defaultdict(set), defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split(",")
            if p[0] == "T" and len(p) >= _T_FIELDS:
                states[int(p[1])][p[2]] = {
                    "pos": np.array([float(v) for v in p[3:6]]),
                    "yaw": math.radians(float(p[6])), "pitch": math.radians(float(p[7])),
                    "ground": p[8] == "1", "hp": float(p[9]), "absorption": float(p[10]),
                    "sprinting": p[11] == "1",  # as the server sees it
                    "keys": p[12], "mode": p[13], "charge": float(p[15]),
                }
            elif p[0] == "S" and len(p) >= 3:
                swings[p[2]].add(int(p[1]))
            elif p[0] == "H" and len(p) >= 4:
                hits[p[3]].append(int(p[1]))
    return states, swings, hits


def _hurt_by_tick(hit_ticks: list[int]) -> dict[int, float]:
    """`self_hurt` after each hit, counting down. A hit during the first half
    of the countdown doesn't restart it, as in vanilla."""
    out, last = {}, -HURT_TICKS
    for t in hit_ticks:
        if t - last >= HURT_TICKS // 2:
            last = t
            out.update({t + k: 1.0 - k / HURT_TICKS for k in range(HURT_TICKS)})
    return out


def _velocity(now: dict, before: dict) -> np.ndarray:
    """The sim's velocity of a player who moved from `before` to `now` in a tick."""
    drag = GROUND_DRAG if now["ground"] else AIR_DRAG
    dx, dy, dz = now["pos"] - before["pos"]
    return np.array([dx * drag, 0.0 if now["ground"] else dy, dz * drag])


def _turn(a: float, b: float) -> float:
    return (b - a + math.pi) % (2 * math.pi) - math.pi


def samples(path: str, player: str) -> tuple[np.ndarray, np.ndarray]:
    """`(observations, actions)` of `player` in one recording. An action row is
    `[move_x, move_z, yaw_delta, pitch_delta, jump, attack, sprint, use_item,
    sneak]`, with keys as -1 / 0 / 1 and turns in radians."""
    states, swings, hits = read_recording(path)
    hurt = {name: _hurt_by_tick(ticks) for name, ticks in hits.items()}
    rows, actions = [], []
    for t in sorted(states):
        # Seen at the end of tick t, answered in tick t + 1; t - 1 gives the velocities.
        before, now, after = (states.get(t + k, {}) for k in (-1, 0, 1))
        others = [n for n in now if n != player]
        if len(others) != 1 or any(n not in s for s in (before, now, after) for n in (player, others[0])):
            continue
        me, enemy = now[player], now[others[0]]
        if any(now[n]["mode"] != "SURVIVAL" or min(now[n]["hp"], after[n]["hp"]) <= 0 for n in now):
            continue
        if any(np.linalg.norm(b[n]["pos"] - a[n]["pos"]) > MAX_STEP for a, b in ((before, now), (now, after)) for n in now):
            continue
        sin, cos = math.sin(me["yaw"]), math.cos(me["yaw"])

        def rot(v):  # world -> yaw frame: x to the left, z ahead
            return v[0] * cos + v[2] * sin, v[2] * cos - v[0] * sin

        rel, vel, enemy_vel = enemy["pos"] - me["pos"], _velocity(me, before[player]), _velocity(enemy, before[others[0]])
        rows.append(features.observation_to_row({
            "self_hp": me["hp"], "self_vel_x": rot(vel)[0], "self_vel_y": vel[1], "self_vel_z": rot(vel)[1],
            "self_yaw": me["yaw"], "self_pitch": me["pitch"], "self_on_ground": me["ground"],
            "self_attack_cooldown": me["charge"], "self_hurt": hurt.get(player, {}).get(t, 0.0),
            "self_sprint_ready": float(me["sprinting"]),
            "self_dist_from_center": 0.5, "time_left": 0.0,
            "enemies": [{
                "hp": enemy["hp"] + enemy["absorption"],
                "rel_x": rot(rel)[0], "rel_y": rel[1], "rel_z": rot(rel)[1],
                "vel_x": rot(enemy_vel)[0], "vel_y": enemy_vel[1], "vel_z": rot(enemy_vel)[1],
                "hurt": hurt.get(others[0], {}).get(t, 0.0),
            }],
        }))
        keys = after[player]["keys"]
        actions.append([
            # The sim's +x is (cos yaw, sin yaw), which is the player's left.
            ("A" in keys) - ("D" in keys), ("W" in keys) - ("S" in keys),
            _turn(me["yaw"], after[player]["yaw"]), after[player]["pitch"] - me["pitch"],
            "j" in keys, t + 1 in swings[player], "r" in keys, 0.0, "n" in keys,
        ])
    return (np.array(rows, dtype=np.float32).reshape(-1, features.OBS_DIM),
            np.array(actions, dtype=np.float32).reshape(-1, 9))


def mirrored(obs: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same fights with left and right swapped, to get twice the data."""
    index, sign = features.mirror_obs_map()
    flipped = actions.copy()
    flipped[:, :4] *= np.array(features.MIRROR_CONTINUOUS, dtype=np.float32)
    return np.concatenate([obs, obs[:, index] * sign]), np.concatenate([actions, flipped])


def _loss(out, actions: torch.Tensor) -> torch.Tensor:
    mean, log_std, binary_logits, *_ = out
    # Movement: how likely a sampled input lands on the pressed side of the
    # threshold, which is what decides the key in the sim.
    edge = math.atanh(KEY_THRESHOLD)
    m, s, key = mean[:, :2], log_std[:, :2].exp(), actions[:, :2]
    positive, negative = torch.special.ndtr((m - edge) / s), torch.special.ndtr((-m - edge) / s)
    p = torch.where(key > 0, positive, torch.where(key < 0, negative, 1.0 - positive - negative))
    move = -torch.log(p.clamp_min(1e-6)).sum(-1)
    turn = F.smooth_l1_loss(mean[:, 2:], _raw_turn(actions), reduction="none", beta=0.1).sum(-1)
    buttons = F.binary_cross_entropy_with_logits(binary_logits, actions[:, 4:], reduction="none").sum(-1)
    return (move + 4.0 * turn + buttons).mean()


def _raw_turn(actions: torch.Tensor) -> torch.Tensor:
    limit = features.active_constants().max_look_delta
    return torch.atanh((actions[:, 2:4] / limit).clamp(-0.97, 0.97))


def train_clone(obs: np.ndarray, actions: np.ndarray, epochs: int = 60, seed: int = 0) -> tuple[ActorCritic, dict]:
    """Fit a policy to the samples (in time order). The last fifth is held back
    to stop before it learns the recording by heart."""
    torch.manual_seed(seed)
    cut = int(len(obs) * 0.8)
    train_x, train_a = (torch.as_tensor(v) for v in mirrored(obs[:cut], actions[:cut]))
    test_x, test_a = torch.as_tensor(obs[cut:]), torch.as_tensor(actions[cut:])

    # Train on normalised inputs, then move the normalisation into the first layer.
    cols = used_columns()
    centre, scale = torch.zeros(obs.shape[1]), torch.zeros(obs.shape[1])
    centre[cols] = train_x[:, cols].mean(0)
    scale[cols] = 1.0 / train_x[:, cols].std(0).clamp_min(MIN_SPREAD)

    model = ActorCritic(obs.shape[1])
    model.continuous_log_std.requires_grad_(False)  # set by hand: movement here, turns below
    model.continuous_log_std[:2] = math.log(MOVE_STD)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state = math.inf, None
    for epoch in range(epochs):
        for batch in torch.randperm(len(train_x)).split(256):
            loss = _loss(model((train_x[batch] - centre) * scale), train_a[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            held_back = _loss(model((test_x - centre) * scale), test_a).item()
        if held_back < best:
            best, best_epoch, best_state = held_back, epoch, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    with torch.no_grad():
        mean = model((test_x - centre) * scale)[0]
        # The person's own spread around the usual turn; the few big flicks don't count.
        spread = (mean[:, 2:] - _raw_turn(test_a)).abs().quantile(0.68, dim=0)
        model.continuous_log_std[2:] = spread.clamp_min(0.05).log()
        first = model.trunk[0]
        first.bias -= first.weight @ (centre * scale)
        first.weight *= scale
        model.slot_logits.weight.zero_()  # always hold the first slot (the sword)
        model.slot_logits.bias.zero_()
        model.slot_logits.bias[0] = 20.0
    return model.eval(), {"held_back_loss": best, "epoch": best_epoch}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="+", help="CSV files of the FightRecorder plugin")
    p.add_argument("--player", required=True, help="name of the player to copy")
    p.add_argument("--out", required=True, help="checkpoint to write")
    p.add_argument("--epochs", type=int, default=60)
    args = p.parse_args()

    parts = [samples(path, args.player) for path in sorted(args.recordings)]
    obs, actions = (np.concatenate(v) for v in zip(*parts))
    if len(obs) < 1000:
        raise SystemExit(f"only {len(obs)} usable ticks of {args.player} - record more fights first")
    log.info("%d usable ticks of %s (%.1f minutes)", len(obs), args.player, len(obs) / 1200)
    if len(obs) < 30 * 1200:
        log.warning("that is little: expect a rough copy, 30 minutes or more is much better")
    model, stats = train_clone(obs, actions, args.epochs)
    log.info("best after %d epochs, loss on held-back fights %.3f", stats["epoch"] + 1, stats["held_back_loss"])
    torch.save({
        "model_state_dict": model.state_dict(), "update": 0, "obs_dim": features.OBS_DIM,
        "wire_version": features.WIRE_VERSION, "frame_stack": 1,
        "arch": {"hidden_size": model.hidden_size, "num_layers": model.num_layers, "slot_dim": model.slot_dim, "lstm_hidden": 0},
        "sim_constants": dict(features.active_constants().__dict__),
    }, args.out)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
