"""Close the holes in a policy: train exploiters against it, then train it
against them.

Self-play and scripted opponents only cover the playstyles that come up by
themselves, and a person quickly finds one that doesn't. Each cycle here:

  1. trains an *exploiter*: a copy of the main policy whose only opponent is the
     frozen main policy, without the human-likeness penalties, so it is free to
     find whatever beats it;
  2. adds it to `<checkpoint-dir>/exploiters/`;
  3. trains the main policy on, with every exploiter so far in its opponent pool
     (`train.py --pinned-opponents`, the ones that still win come up most).

`<checkpoint-dir>/latest.pt` has to exist (a policy that can already fight).
Everything after `--` goes to `train.py`. Ctrl+C saves and stops; started
again, it finishes an interrupted main step, but an interrupted exploiter starts
over.

    python training/python/league.py --checkpoint-dir runs/x -- --reward-win 2 ...
"""

import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys

import torch

from logging_setup import get_logger

log = get_logger(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))
# An exploiter may look as odd as it likes: argparse keeps the last value.
FREE = [arg for name in ("sweep", "turn", "turn-jerk", "aim-error", "swing-waste", "fidget", "jump", "strafe-bias")
        for arg in (f"--reward-{name}-penalty", "0")] + ["--mirror-coef", "0"]
# The main policy resumes near the end of train.py's schedule every cycle, where
# the learning rate would be almost 0, so it gets a fixed one.
STEADY = ["--no-anneal-lr", "--lr", "1e-4", "--ent-coef", "0.003", "--ent-coef-final", "0.003"]
JUMP = 0  # row of the jump button in the binary head


def train(checkpoint_dir: str, until: int, args: list) -> None:
    cmd = [sys.executable, os.path.join(HERE, "train.py"), "--checkpoint-dir", checkpoint_dir,
           *args, "--total-updates", str(until)]
    proc = subprocess.Popen(cmd, start_new_session=True)  # so Ctrl+C reaches it once, from here
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        proc.wait()
        raise
    if code:
        raise SystemExit(f"train.py failed with exit code {code}")


def update_of(checkpoint: str) -> int:
    return torch.load(checkpoint, map_location="cpu", weights_only=False)["update"]


def start_exploiter(main_ckpt: str, exploiter_dir: str) -> None:
    """A copy of the main policy that presses jump 12% of the time again: a main
    policy that learned to never jump would otherwise never find a crit."""
    ckpt = torch.load(main_ckpt, map_location="cpu", weights_only=False)
    ckpt["model_state_dict"]["binary_logits.weight"][JUMP] = 0.0
    ckpt["model_state_dict"]["binary_logits.bias"][JUMP] = -2.0
    ckpt["update"] = 0
    ckpt.pop("optimizer_state_dict", None)
    shutil.rmtree(exploiter_dir, ignore_errors=True)
    os.makedirs(exploiter_dir)
    torch.save(ckpt, os.path.join(exploiter_dir, "latest.pt"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint-dir", required=True, help="the main policy's checkpoints")
    ap.add_argument("--cycles", type=int, default=5, help="stop once there are this many exploiters")
    ap.add_argument("--exploiter-updates", type=int, default=300)
    ap.add_argument("--main-updates", type=int, default=400)
    ap.add_argument("train_args", nargs="*", help="arguments for train.py, after --")
    args = ap.parse_args()

    main_dir = os.path.abspath(args.checkpoint_dir)
    latest = os.path.join(main_dir, "latest.pt")
    pinned, work = os.path.join(main_dir, "exploiters"), os.path.join(main_dir, "exploiter-work")
    target = os.path.join(work, "target")
    if not os.path.isfile(latest):
        raise SystemExit(f"{latest} not found - train a policy that can fight first")
    os.makedirs(pinned, exist_ok=True)
    goal_file = os.path.join(main_dir, "league_goal.txt")  # update the current main step runs to

    def train_main() -> None:
        with open(goal_file) as f:
            goal = int(f.read())
        if update_of(latest) < goal:
            log.info("training the main policy to update %d", goal)
            train(main_dir, goal, [*STEADY, *args.train_args, "--pinned-opponents", pinned])

    try:
        if os.path.isfile(goal_file):
            train_main()
        while (cycle := len(glob.glob(os.path.join(pinned, "*.pt"))) + 1) <= args.cycles:
            log.info("cycle %d/%d: training an exploiter for %d updates", cycle, args.cycles, args.exploiter_updates)
            start_exploiter(latest, work)
            os.makedirs(target)
            shutil.copy(latest, os.path.join(target, "main.pt"))
            train(work, args.exploiter_updates, [
                *args.train_args, *FREE, "--opponent-fraction", "1", "--scripted-opponent-prob", "0",
                "--opponent-pool-size", "0", "--opponent-snapshot-every", "0", "--pinned-opponents", target])
            with open(goal_file, "w") as f:
                f.write(str(update_of(latest) + args.main_updates))
            os.replace(os.path.join(work, "latest.pt"), os.path.join(pinned, f"exploiter_{cycle:02d}.pt"))
            train_main()
    except KeyboardInterrupt:
        log.info("stopped; checkpoints are saved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
