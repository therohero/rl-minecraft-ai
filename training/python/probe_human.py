"""Human-likeness check: how does a checkpoint *behave* in real sim matches?

`probe_aim.py` asks what a policy would do in 20 frozen situations; this plays
it against the scripted bot and measures what an onlooker would notice:

  * **facing** - share of ticks with the enemy within 30 deg of the crosshair;
  * **lost enemy** - share of ticks in which the enemy has been behind the player
    for over 2 s (some matches start looking away, so it has to turn around);
  * **turn back** - of the times the enemy was suddenly behind (over 135 deg, less than
    90 a tick before, or at the start), the share in which it faced it within 1.5 s;
  * **spins** - full 360 deg turns in one direction, per minute;
  * **turn rate** - mean crosshair yaw speed (deg/s);
  * **shake** - how often per second the yaw turn flips direction (> 1 deg/tick
    on both sides, so tiny corrections don't count);
  * **swinging** - share of ticks attack is held, and how many of those had the
    enemy roughly in the crosshair and in reach;
  * **buttons** - share of ticks jump / sneak / use is held, and how often per
    second one of them or the strafe direction changes. Use only has a limit
    with the sword kit, where right-clicking does nothing.

  * **strafing** - share of strafing that went to the fighter's favourite side
    (50 = balanced, 100 = always circles the same way);
  * **plain hits** - share of hits that are neither sprint hits nor crits (sweeps,
    and hits before the sword recharged);
  * **crits** - share of hits that did clearly more damage than a sprint hit;
  * **sprint hits / W-taps** - share of hits with sprint knockback, and how often
    per second forward is let go (needed before the next sprint hit).

The scripted bot's own numbers are printed next to it as a reference: it
always faces its enemy and only swings in range. The PASS/FAIL limits are
rules of thumb for "not obviously a bot", not a model of a real player.

    python training/python/probe_human.py --checkpoint-dir training/checkpoints
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

import features
from env import CHECKPOINT_DIR, DEFAULT_SIM_BINARY, SelfPlayArenaEnv
from evaluate import _sim_config_file, load_policy, policy_actions, resolve_checkpoint
from opponents import SCRIPTED_STYLES, STRAFE_HABITS, ScriptedOpponent, enemy0_offset

TICKS_PER_SECOND = 20
FACING_RAD = math.radians(30)
TURN_BACK_TICKS = 30
SHAKE_RAD = math.radians(1)
REACH = 3.5
STRAFE_DEAD_ZONE = 0.25  # below this neither live client presses a strafe key
# metric -> (limit, True = must be at least / False = at most)
LIMITS = {
    "facing_pct": (75.0, True),
    "lost_enemy_pct": (1.0, False),
    "turn_back_pct": (90.0, True),
    "spins_per_min": (1.0, False),
    "shakes_per_s": (3.0, False),
    "swing_on_target_pct": (50.0, True),
    "jump_pct": (30.0, False),
    "sneak_pct": (10.0, False),
    "use_pct": (10.0, False),
    "button_changes_per_s": (4.0, False),
    "strafe_one_side_pct": (75.0, False),
    "sprint_hit_pct": (30.0, True),
    "plain_hit_pct": (10.0, False),
    "win_pct": (50.0, True),
}


class Tracker:
    """Accumulates the behaviour metrics for a fixed set of slots."""

    def __init__(self, n: int) -> None:
        self.behind = np.zeros(n)  # ticks in a row with the enemy behind
        self.lost = 0
        self.prev_error = np.zeros(n)
        self.turning = np.full(n, -1)  # ticks since the enemy was suddenly behind, -1 = it isn't
        self.turn_backs = self.turned_back = 0
        self.turned = np.zeros(n)  # signed yaw since the last direction change
        self.prev_yaw = np.zeros(n)
        self.ticks = self.seen = self.facing = self.spins = self.shakes = 0
        self.swings = self.on_target = 0
        self.yaw_sum = 0.0
        self.leaps = 0
        self.held = np.zeros(3)  # ticks jump / sneak / use were down
        self.prev_buttons = np.zeros((n, 4))
        self.changes = 0
        self.sides = np.zeros((n, 2))  # ticks strafing left / right
        self.prev_forward = np.zeros(n, dtype=bool)
        self.taps = self.straight = 0

    def update(self, obs: np.ndarray, actions: np.ndarray, dones: np.ndarray) -> None:
        """`obs` is what the actions were chosen from."""
        e = enemy0_offset()
        present = obs[:, e] > 0.5
        rel_x, rel_z = obs[:, e + 2], obs[:, e + 4]
        yaw, attack = actions[:, 2], actions[:, 5] > 0.5
        error = np.abs(np.arctan2(-rel_x, rel_z))

        self.ticks += len(yaw)
        self.seen += int(present.sum())
        self.facing += int((present & (error < FACING_RAD)).sum())
        self.behind = np.where(present & (error > math.pi / 2) & ~dones, self.behind + 1, 0)
        self.lost += int((self.behind > 2 * TICKS_PER_SECOND).sum())
        self._update_turn_back(error, present, dones)
        self.yaw_sum += float(np.abs(yaw).sum())
        self.swings += int(attack.sum())
        self.on_target += int((attack & present & (error < FACING_RAD) & (np.hypot(rel_x, rel_z) < REACH)).sum())
        strafe = np.where(np.abs(actions[:, 0]) > STRAFE_DEAD_ZONE, np.sign(actions[:, 0]), 0.0)
        buttons = np.column_stack([actions[:, [4, 8, 7]] > 0.5, strafe])
        self.leaps += int(((actions[:, 4] > 0.5) & (obs[:, 8] > 0.5)).sum())
        self.held += buttons[:, :3].sum(axis=0)
        self.changes += int((buttons != self.prev_buttons).sum())
        self.prev_buttons = buttons
        self.sides += np.column_stack([strafe < 0, strafe > 0])
        forward = actions[:, 1] > STRAFE_DEAD_ZONE
        self.taps += int((self.prev_forward & ~forward).sum())
        self.straight += int((forward & (strafe == 0)).sum())
        self.prev_forward = forward
        flipped = yaw * self.prev_yaw < 0
        self.shakes += int((flipped & (np.abs(yaw) > SHAKE_RAD) & (np.abs(self.prev_yaw) > SHAKE_RAD)).sum())
        self.turned = np.where(flipped, yaw, self.turned + yaw)
        full = np.abs(self.turned) >= 2 * math.pi
        self.spins += int(full.sum())
        self.turned[full | dones] = 0.0
        self.prev_yaw = np.where(dones, 0.0, yaw)

    def _update_turn_back(self, error: np.ndarray, present: np.ndarray, dones: np.ndarray) -> None:
        self.turning = np.where(self.turning >= 0, self.turning + 1, -1)
        faced = (self.turning >= 0) & present & (error < FACING_RAD)
        self.turned_back += int(faced.sum())
        self.turn_backs += int((faced | (self.turning >= TURN_BACK_TICKS)).sum())
        self.turning[faced | (self.turning >= TURN_BACK_TICKS)] = -1
        self.turning[(self.turning < 0) & present & (error > math.radians(135)) & (self.prev_error < math.pi / 2)] = 0
        # A match that ends cuts the turn short, which says nothing about it.
        self.turning[dones] = -1
        self.prev_error = np.where(dones, 0.0, error)

    def summary(self) -> dict:
        seconds = max(self.ticks, 1) / TICKS_PER_SECOND
        return {
            "facing_pct": 100 * self.facing / max(self.seen, 1),
            "lost_enemy_pct": 100 * self.lost / max(self.seen, 1),
            # With none to judge (views aren't thrown around) it counts as fine.
            "turn_back_pct": 100 * self.turned_back / self.turn_backs if self.turn_backs else 100.0,
            "spins_per_min": 60 * self.spins / seconds,
            "turn_deg_per_s": math.degrees(self.yaw_sum) / seconds,
            "shakes_per_s": self.shakes / seconds,
            "swing_pct": 100 * self.swings / max(self.ticks, 1),
            "swing_on_target_pct": 100 * self.on_target / max(self.swings, 1),
            **{k: 100 * h / max(self.ticks, 1) for k, h in zip(("jump_pct", "sneak_pct", "use_pct"), self.held)},
            "leaps_per_s": self.leaps / seconds,
            "button_changes_per_s": self.changes / seconds,
            "strafe_one_side_pct": 100 * self.sides.max(axis=1).sum() / max(self.sides.sum(), 1),
            "straight_forward_pct": 100 * self.straight / max(self.ticks, 1),
            "w_taps_per_s": self.taps / seconds,
        }


PLAIN, SPRINT, CRIT = range(3)


class SwingKinds:
    """What kind of hit each player's last swing was. It is decided when the swing
    starts; with ping the damage comes ticks later, when a sprint hit has already
    ended the attacker's sprint."""

    _CHARGE, _SPRINT_READY = 9, 29

    def __init__(self, n: int) -> None:
        self.kind = np.zeros(n, dtype=int)

    def update(self, before: np.ndarray, after: np.ndarray, swept: np.ndarray) -> np.ndarray:
        """`before` / `after`: observations around one step; `swept`: its plain-hit flags."""
        was, now = before[:, self._CHARGE], after[:, self._CHARGE]
        swung = (now < was) | ((now == was) & (now < 0.5))
        kind = np.where(swept, PLAIN, np.where(before[:, self._SPRINT_READY] > 0.5, SPRINT, CRIT))
        self.kind = np.where(swung, kind, self.kind)
        return self.kind


class ComboCounter:
    """Share of hits that continue a combo (landed since the last hit taken) and
    of hits with sprint knockback."""

    def __init__(self, n: int) -> None:
        self.streak = np.zeros(n, dtype=int)
        self.hits = self.combo_hits = self.longest = self.sprint_hits = self.plain_hits = 0
        self.damages: list[np.ndarray] = []
        self.sprint_damages: list[np.ndarray] = []

    def update(self, dealt: np.ndarray, taken: np.ndarray, dones: np.ndarray, sprint_hit: np.ndarray,
               plain_hit: np.ndarray) -> None:
        hit, got_hit = dealt > 0, taken > 0
        self.sprint_hits += int((hit & sprint_hit).sum())
        self.plain_hits += int((hit & plain_hit).sum())
        self.hits += int(hit.sum())
        self.damages.append(dealt[hit])
        self.sprint_damages.append(dealt[hit & sprint_hit])
        self.combo_hits += int((hit & ~got_hit & (self.streak > 0)).sum())
        self.streak = np.where(got_hit | dones, 0, self.streak + hit)
        self.longest = max(self.longest, int(self.streak.max(initial=0)))

    def crit_pct(self) -> float:
        """The sim doesn't report crits, but a sprint hit never is one."""
        sprint = np.concatenate(self.sprint_damages or [np.zeros(0)])
        # Against somebody who never sprints there is nothing to compare with.
        return 100 * float((np.concatenate(self.damages) > 1.2 * np.median(sprint)).mean()) if sprint.size else 0.0

    def summary(self) -> dict:
        return {"crit_pct": self.crit_pct(), "combo_hit_pct": 100 * self.combo_hits / max(self.hits, 1), "longest_combo": self.longest,
                "sprint_hit_pct": 100 * self.sprint_hits / max(self.hits, 1),
                "plain_hit_pct": 100 * self.plain_hits / max(self.hits, 1)}


def verdict(stats: dict, limits: dict = LIMITS) -> dict:
    return {k: (stats[k] >= lim if at_least else stats[k] <= lim) for k, (lim, at_least) in limits.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="latest.pt", help="path or name in --checkpoint-dir")
    ap.add_argument("--checkpoint-dir", default=CHECKPOINT_DIR)
    ap.add_argument("--sim-binary", default=DEFAULT_SIM_BINARY)
    ap.add_argument("--ticks", type=int, default=3700, help="ticks per arena (default ~2 full matches)")
    ap.add_argument("--num-arenas", type=int, default=64)
    ap.add_argument("--port", type=int, default=9997, help="UDP port (not the trainer's, so both can run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--style", default="all", choices=("all", *SCRIPTED_STYLES), help="how the scripted enemy fights")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of the deterministic mode")
    ap.add_argument("--json", action="store_true", help="print one JSON line instead of the table")
    args = ap.parse_args()

    path = resolve_checkpoint(args.checkpoint, os.path.abspath(args.checkpoint_dir))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("frame_stack", 1) != 1 or ckpt.get("arch", {}).get("lstm_hidden", 0):
        raise SystemExit("probe_human.py only supports frame_stack=1 MLP checkpoints")
    config_path, owned = _sim_config_file(path, None, None)
    env = None
    try:
        env = SelfPlayArenaEnv(num_arenas=args.num_arenas, sim_binary=args.sim_binary, port=args.port,
                               sim_config_path=config_path, seed=args.seed)
        model = load_policy(path, torch.device("cpu"), 1)
        team = env.num_slots // env.num_arenas // 2
        mine = (np.arange(env.num_slots) // team) % 2 == 0
        me, bot = Tracker(int(mine.sum())), Tracker(int((~mine).sum()))
        my_combos, bot_combos = ComboCounter(int(mine.sum())), ComboCounter(int((~mine).sum()))
        swings = SwingKinds(env.num_slots)
        won = lost = drawn = 0
        styles = SCRIPTED_STYLES if args.style == "all" else (args.style,)
        style_of = np.arange(env.num_arenas) * team % len(styles)
        scripted = ScriptedOpponent(styles, STRAFE_HABITS)
        ended, wins = np.zeros(len(styles)), np.zeros(len(styles))
        obs = env.reset()
        for _ in range(args.ticks):
            actions = np.zeros((env.num_slots, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
            actions[mine], _ = policy_actions(model, torch.as_tensor(obs[mine]), args.sample)
            actions[~mine] = scripted.actions(obs[~mine])
            next_obs, _, dones, info = env.step(actions)
            me.update(obs[mine], actions[mine], dones[mine])
            bot.update(obs[~mine], actions[~mine], dones[~mine])
            dealt, taken = info["raw"][:, features.WIRE_DAMAGE_DEALT], info["raw"][:, features.WIRE_DAMAGE_TAKEN]
            kind = swings.update(obs, next_obs, info["raw"][:, features.WIRE_SWEPT] > 0.5)
            sprint_hit, plain_hit = kind == SPRINT, kind == PLAIN
            for counter, rows in ((my_combos, mine), (bot_combos, ~mine)):
                counter.update(dealt[rows], taken[rows], dones[rows], sprint_hit[rows], plain_hit[rows])
            first = np.arange(env.num_arenas) * 2 * team
            won += int(info["won"][first].sum())
            np.add.at(ended, style_of, dones[first])
            np.add.at(wins, style_of, info["won"][first])
            lost += int(info["lost"][first].sum())
            drawn += int((dones[first] & ~info["won"][first] & ~info["lost"][first]).sum())
            obs = next_obs
    finally:
        if env is not None:
            env.close()
        if owned and config_path and os.path.isfile(config_path):
            os.unlink(config_path)

    matches = max(won + lost + drawn, 1)
    stats = {**me.summary(), **my_combos.summary(), "win_pct": 100 * won / matches, "loss_pct": 100 * lost / matches,
             "draw_pct": 100 * drawn / matches, "matches": won + lost + drawn,
             "win_pct_by_style": {s: round(100 * w / max(n, 1), 1) for s, w, n in zip(styles, wins, ended)}, "update": ckpt.get("update")}
    limits = dict(LIMITS)
    if (ckpt.get("sim_config") or {}).get("kit", "sword") != "sword":
        del limits["use_pct"]  # shield, bow and food need right-click
    ok = verdict(stats, limits)
    if args.json:
        print(json.dumps({**{k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()},
                          "human_like": all(ok.values())}))
        return 0
    ref = {**bot.summary(), **bot_combos.summary()}
    print(f"{os.path.basename(path)} (update {ckpt.get('update')}) vs scripted, {stats['matches']} matches: "
          f"won {stats['win_pct']:.0f}%  lost {stats['loss_pct']:.0f}%  drew {stats['draw_pct']:.0f}%")
    print(f"{'metric':<22}{'policy':>9}{'scripted':>10}   limit")
    for k in ref:
        lim = limits.get(k)
        note = f"{'>=' if lim[1] else '<='} {lim[0]:g}  {'PASS' if ok[k] else 'FAIL'}" if lim else ""
        print(f"{k:<22}{stats[k]:>9.1f}{ref[k]:>10.1f}   {note}")
    print(f"{'win_pct':<22}{stats['win_pct']:>9.1f}{'':>10}   >= {LIMITS['win_pct'][0]:g}  {'PASS' if ok['win_pct'] else 'FAIL'}")
    print("won against each style: " + ", ".join(f"{s} {w:.0f}%" for s, w in stats["win_pct_by_style"].items()))
    print("looks human-like" if all(ok.values()) else "does NOT look human-like yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
