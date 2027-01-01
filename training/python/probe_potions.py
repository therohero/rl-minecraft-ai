"""Does a checkpoint use its splash potions? Plays real sim matches against the scripted
styles, with every `POTION_HABITS` playstyle, and prints per habit:

  * how many matches it won;
  * healing potions thrown per minute, its health when it threw them, and how much
    health it got back within 0.6 s (8 is a perfect throw);
  * the share of its time with strength, speed and regeneration running;
  * how often it died with healing potions left on its hotbar.

    python training/python/probe_potions.py --checkpoint training/checkpoints/latest.pt
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

import features
from env import DEFAULT_SIM_BINARY, SelfPlayArenaEnv
from evaluate import Player, _sim_config_file, load_policy
from opponents import POTION_HABITS, SCRIPTED_STYLES, STRAFE_HABITS, ScriptedOpponent

LANDS_WITHIN = 12  # ticks from a throw until the health counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sim-binary", default=DEFAULT_SIM_BINARY)
    ap.add_argument("--sim-config", default=None, help="default: the one the checkpoint was trained with")
    ap.add_argument("--ticks", type=int, default=3600)
    ap.add_argument("--num-arenas", type=int, default=85)
    ap.add_argument("--port", type=int, default=9996)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of the deterministic mode")
    ap.add_argument("--json", action="store_true", help="print one JSON line instead of the table")
    args = ap.parse_args()

    config, owned = _sim_config_file(args.checkpoint, args.sim_config, None)
    env = None
    try:
        env = SelfPlayArenaEnv(num_arenas=args.num_arenas, sim_binary=args.sim_binary, port=args.port,
                               sim_config_path=config, seed=args.seed)
        n = env.num_arenas
        habit = np.arange(n) % len(POTION_HABITS)
        player = Player(load_policy(args.checkpoint, torch.device("cpu"), 1), n, args.sample)
        foe = ScriptedOpponent(SCRIPTED_STYLES, STRAFE_HABITS, POTION_HABITS)
        buffs = [features.effects_offset() + e for e in features.SPLASH_EFFECTS.values() if e is not None]
        count = {k: np.zeros(len(POTION_HABITS)) for k in ("won", "matches", "thrown", "died", "died_with_healing")}
        buffed, health_at, healed, open_throws = np.zeros(len(buffs)), [], [], []
        obs = env.reset()
        for _ in range(args.ticks):
            actions = np.zeros((2 * n, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
            actions[0::2], actions[1::2] = player.actions(obs[0::2]), foe.actions(obs[1::2])
            after, _, done, info = env.step(actions)
            mine, now, over = obs[0::2], after[0::2], done[0::2]
            had = features.hotbar_items(mine) == features.SPLASH_HEALING
            # Potions don't stack, so a throw leaves its slot empty.
            threw = (had & (features.hotbar_items(now) == 0)).any(1) & ~over
            open_throws = [[i, t - 1, best] for i, t, best in open_throws if not over[i]]
            for throw in open_throws:
                throw[2] = max(throw[2], float(now[throw[0], 0] - mine[throw[0], 0]) * features.MAX_HP)
            healed += [best for _, t, best in open_throws if t <= 0]
            open_throws = [o for o in open_throws if o[1] > 0] + [[i, LANDS_WITHIN, 0.0] for i in np.flatnonzero(threw)]
            health_at.extend(mine[threw, 0] * features.MAX_HP)
            buffed += (mine[:, buffs] > 0).sum(0)
            lost = info["lost"][0::2] & over
            for key, rows in (("won", info["won"][0::2] & over), ("matches", over), ("thrown", threw), ("died", lost),
                              ("died_with_healing", lost & had.any(1))):
                np.add.at(count[key], habit, rows)
            player.reset(over)
            obs = after
    finally:
        if env is not None:
            env.close()
        if owned and config:
            os.unlink(config)

    minutes = args.ticks / 1200 * np.bincount(habit, minlength=len(POTION_HABITS))
    stats = {
        "win_pct": {h: round(100 * float(w) / max(float(m), 1), 1) for h, w, m in zip(POTION_HABITS, count["won"], count["matches"])},
        "matches": int(count["matches"].sum()),
        "heals_per_min": {h: round(float(t / m), 2) for h, t, m in zip(POTION_HABITS, count["thrown"], minutes)},
        "health_at_throw": round(float(np.mean(health_at)), 1) if health_at else None,
        "healed_per_throw": round(float(np.mean(healed)), 1) if healed else None,
        "buffed_pct": dict(zip(("strength", "speed", "regeneration"), (100 * buffed / (args.ticks * n)).round(1).tolist())),
        "died_with_healing_pct": round(100 * count["died_with_healing"].sum() / max(count["died"].sum(), 1), 1),
    }
    print(json.dumps(stats) if args.json else "\n".join(f"{k:22} {v}" for k, v in stats.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
