"""End-to-end smoke test for the training loop - the thing to run to verify
a training-side change actually works, not just that the unit tests pass.

It launches the real Rust sim + `train.py` against throwaway checkpoint
dirs, on a deliberately tiny config (few arenas, short rollouts,
a handful of updates), several checks at a time (`--jobs`), then asserts on
the runs' own log output + the files they left behind:

  1. a fresh run trains N updates, writes `latest.pt` + numbered snapshots
     (honouring --keep-checkpoints), freezes opponent-league snapshots, and
     writes the --metrics-csv;
  2. a second run *resumes* from `latest.pt` at the right update and runs
     on to a higher update count;
  3. `evaluate.py` rates the resulting checkpoints against each other + the
     scripted bot and prints an Elo table;
  4. a `--frame-stack 3` run trains, resumes, and evaluates; a stack
     mismatch on resume is rejected and `export_model.py` now exports it
     (live frame stacking - see azalea-bot/README.md);
  5. a `--sim-config` with splash potions + enchantments trains and
     evaluates without error;
  6. a `--terrain-curriculum-updates` run ramps the terrain amplitude up
     via mid-run sim relaunches and completes;
  7. an `--lstm` (recurrent head) run trains, resumes, and evaluates; a head
     mismatch on resume is rejected, and `export_model.py` exports the
     recurrent checkpoint for live play (see tests/test_inference_server.py
     for the `/act` `lstm_state` wire contract that export feeds); combining
     `--lstm` with `--frame-stack` is still refused at export (untested live
     interaction);
  8. a `--pipeline-rollout` run (background-thread rollout collection
     overlapped with the PPO update) trains, resumes, and survives a
     terrain-curriculum sim relaunch mid-run without desyncing or hanging;
  9. a run with the reward-shaping flags (`--reward-approach-per-block`,
     `--reward-aim-bonus`, `--reward-draw-penalty` and the human-likeness
     penalties) reaches the sim (its
     strict config parser would reject an unknown field) and trains.

Exit code 0 = the training loop is healthy. Non-zero prints what failed.

Usage:
    python smoke_train.py                 # uses ../sim/target/release/mc_pvp_sim
    python smoke_train.py --sim-binary /path/to/mc_pvp_sim
    python smoke_train.py --keep          # don't delete the temp dir (to inspect)

This is a test harness, not a training entry point - `run.sh` is that.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from env import DEFAULT_SIM_BINARY

HERE = os.path.dirname(os.path.abspath(__file__))

# Small enough that both runs finish fast; big enough to exercise a real
# rollout, a PPO update, a checkpoint save/prune, and the opponent league.
FRESH_UPDATES = 6
RESUME_UPDATES = 10
COMMON_ARGS = [
    "--num-arenas", "16",
    "--rollout-len", "8",
    "--log-every", "2",
    "--metrics-csv",
    "--checkpoint-every", "3",
    "--keep-checkpoints", "2",
    "--opponent-fraction", "0.3",
    "--opponent-pool-size", "3",
    "--opponent-snapshot-every", "2",
    "--seed", "0",
    "--device", "cpu",
]


class SmokeFailure(RuntimeError):
    pass


class Runner:
    """Starts the commands of one check on its own sim port and collects what it
    reports, so that several checks can run at the same time."""

    def __init__(self, sim_binary: str, tmp: str, port: int) -> None:
        self.sim_binary, self.tmp, self.port = sim_binary, tmp, port
        self.report: list[str] = []

    def say(self, text: str) -> None:
        self.report.append(text)

    def command(self, cmd: list[str], what: str) -> str:
        cmd = [*cmd, "--port", str(self.port)]
        self.say(f"  $ {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=300)
        out = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise SmokeFailure(f"{what} exited {proc.returncode}:\n{_indent(out)}")
        return out

    def train(self, checkpoint_dir: str, total_updates: int, fresh: bool, extra: list[str] | None = None) -> str:
        cmd = [
            sys.executable, os.path.join(HERE, "train.py"),
            "--sim-binary", self.sim_binary,
            "--checkpoint-dir", checkpoint_dir,
            "--total-updates", str(total_updates),
            *COMMON_ARGS,
            *(extra or []),
        ]
        if fresh:
            cmd.append("--fresh")
        return self.command(cmd, "train.py")

    def evaluate(self, checkpoint_dir: str) -> str:
        return self.command([
            sys.executable, os.path.join(HERE, "evaluate.py"),
            "--sim-binary", self.sim_binary,
            "--checkpoint-dir", checkpoint_dir,
            "--num-arenas", "16",
            "--matches-per-pair", "6",
            "--match-time", "8",
            "--max-ladder", "3",
            "--seed", "0",
        ], "evaluate.py")

    def export(self, checkpoint: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, os.path.join(HERE, "export_model.py"),
               "--checkpoint", checkpoint, "--out-dir", os.path.join(os.path.dirname(checkpoint), "model")]
        self.say(f"  $ {' '.join(cmd)}")
        return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=120)


def _indent(text: str, prefix: str = "    | ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def _require(cond: bool, msg: str, log: str) -> None:
    if not cond:
        raise SmokeFailure(f"{msg}\n--- run log ---\n{_indent(log)}")


def _last_update_in_log(log: str) -> int:
    updates = [int(m) for m in re.findall(r"\bupdate=(\d+)", log)]
    if not updates:
        raise SmokeFailure(f"no 'update=<n>' lines in the run log:\n{_indent(log)}")
    return max(updates)


def check_core(run: Runner) -> None:
    """Fresh run, resume, metrics and evaluation."""
    ckpt = os.path.join(run.tmp, "checkpoints")
    run.say(f"fresh run: {FRESH_UPDATES} updates -> {ckpt}")
    log1 = run.train(ckpt, FRESH_UPDATES, fresh=True)
    _require(os.path.isfile(os.path.join(ckpt, "latest.pt")), "fresh run left no latest.pt", log1)
    numbered = sorted(f for f in os.listdir(ckpt) if re.match(r"policy_update_\d+\.pt$", f))
    _require(bool(numbered), "fresh run left no numbered checkpoint", log1)
    _require(len(numbered) <= 2, f"--keep-checkpoints 2 not honoured: {numbered}", log1)
    _require("added policy snapshot to opponent pool" in log1,
             "no opponent-league snapshot was frozen during the fresh run", log1)
    league = os.path.join(ckpt, "league")
    persisted = sorted(f for f in os.listdir(league)) if os.path.isdir(league) else []
    _require(bool(persisted), "opponent league was not persisted to checkpoints/league/", log1)
    _require(len(persisted) <= 3, f"--opponent-pool-size 3 not honoured on disk: {persisted}", log1)
    _require(_last_update_in_log(log1) == FRESH_UPDATES,
             f"fresh run stopped at update {_last_update_in_log(log1)}, expected {FRESH_UPDATES}", log1)
    run.say(f"      ok: latest.pt + {len(numbered)} numbered snapshot(s) + {len(persisted)} league snapshot(s)")

    run.say(f"resume run: continue to {RESUME_UPDATES} updates")
    log2 = run.train(ckpt, RESUME_UPDATES, fresh=False)
    m = re.search(r"resumed from .*latest\.pt at update=(\d+)", log2)
    _require(m is not None, "resume run did not log 'resumed from ... at update=<n>'", log2)
    _require(int(m.group(1)) == FRESH_UPDATES + 1,
             f"resumed at update={m.group(1)}, expected {FRESH_UPDATES + 1}", log2)
    _require(re.search(r"loaded \d+ opponent-league snapshot", log2) is not None,
             "resume run did not reload the persisted opponent league", log2)
    _require(_last_update_in_log(log2) == RESUME_UPDATES,
             f"resume run stopped at update {_last_update_in_log(log2)}, expected {RESUME_UPDATES}", log2)
    run.say("      ok: resumed from latest.pt at the right update, reloaded the league, ran on")

    csv_path = os.path.join(ckpt, "metrics.csv")
    _require(os.path.isfile(csv_path), "no metrics.csv was written", log1 + log2)
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    updates = [int(r["update"]) for r in rows]
    _require(updates == sorted(updates) and len(updates) >= 4,
             f"metrics.csv update column looks wrong: {updates}", log1 + log2)
    _require(updates[-1] == RESUME_UPDATES,
             f"metrics.csv last row is update {updates[-1]}, expected {RESUME_UPDATES}", log1 + log2)
    for col in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "win_rate"):
        _require(col in rows[0], f"metrics.csv is missing the '{col}' column", log1 + log2)
    run.say(f"      ok: metrics.csv has {len(rows)} rows through update {updates[-1]} (appended on resume)")

    run.say("eval run: rate the checkpoints against each other + scripted")
    log3 = run.evaluate(ckpt)
    _require("evaluating" in log3 and "players" in log3, "evaluate.py did not start a tournament", log3)
    _require(re.search(r"candidate:latest\.pt\b.*<- candidate", log3) is not None,
             "evaluate.py report is missing the candidate row", log3)
    _require(re.search(r"score vs the field \(\d+ matches\)", log3) is not None,
             "evaluate.py did not print the candidate summary", log3)
    _require("vs scripted" in log3, "evaluate.py did not play the scripted bot", log3)
    run.say("      ok: Elo table printed with the candidate rated against the ladder")


def check_frame_stack(run: Runner) -> None:
    """--frame-stack trains, resumes, evaluates and exports."""
    fs_ckpt = os.path.join(run.tmp, "fs")
    run.say(f"frame-stack run: --frame-stack 3 fresh + resume + eval -> {fs_ckpt}")
    fs1 = run.train(fs_ckpt, 4, fresh=True, extra=["--frame-stack", "3"])
    _require("frame_stack 3" in fs1, "train.py did not report the stacked obs_dim", fs1)
    fs2 = run.train(fs_ckpt, 8, fresh=False, extra=["--frame-stack", "3"])
    _require(re.search(r"resumed from .*at update=5", fs2) is not None,
             "frame-stack run did not resume at the right update", fs2)

    # resuming the same dir with a different --frame-stack must be rejected
    mismatch = subprocess.run(
        [sys.executable, os.path.join(HERE, "train.py"), "--sim-binary", run.sim_binary,
         "--checkpoint-dir", fs_ckpt, "--total-updates", "8", "--port", str(run.port), *COMMON_ARGS, "--frame-stack", "1"],
        cwd=HERE, capture_output=True, text=True, timeout=120)
    _require(mismatch.returncode != 0 and "frame-stack" in (mismatch.stdout + mismatch.stderr).lower(),
             "resuming with a different --frame-stack should have been rejected",
             mismatch.stdout + mismatch.stderr)

    fs_eval = run.evaluate(fs_ckpt)
    _require("frame_stack=3" in fs_eval, "evaluate.py did not pick up the candidate's frame_stack", fs_eval)
    exp = run.export(os.path.join(fs_ckpt, "latest.pt"))
    _require(exp.returncode == 0, "export_model.py should export a frame-stacked checkpoint now that "
             "live frame stacking exists", exp.stdout + exp.stderr)
    with open(os.path.join(run.tmp, "fs", "model", "spec.json")) as f:
        fs_spec = json.load(f)
    _require(fs_spec.get("frame_stack") == 3, f"spec.json frame_stack={fs_spec.get('frame_stack')}, expected 3",
             exp.stdout + exp.stderr)
    run.say("      ok: frame stacking trains, resumes, evaluates, exports for live play (spec frame_stack=3)")


def check_potions(run: Runner) -> None:
    """A splash potion and enchantment config."""
    pot_ckpt = os.path.join(run.tmp, "pot")
    cfg_path = os.path.join(run.tmp, "pot.json")
    with open(cfg_path, "w") as f:
        f.write('{"kit":"uhc","splash_potions":{"poison":4,"speed":2},'
                '"enchants":{"fire_aspect":2,"flame":1,"knockback_resistance":0.3}}')
    run.say(f"potions + enchants config run: --sim-config {cfg_path}")
    pot = run.train(pot_ckpt, 4, fresh=True, extra=["--sim-config", cfg_path])
    _require(_last_update_in_log(pot) == 4, f"potion/enchant run stopped early: {_last_update_in_log(pot)}", pot)
    run.evaluate(pot_ckpt)
    run.say("      ok: a potion + enchant loadout trains and evaluates without error")


def check_pot(run: Runner) -> None:
    """teach_potions.py on a sword policy, the pot kit from there, and probe_potions.py on the result."""
    sword, ckpt = os.path.join(run.tmp, "pot_sword"), os.path.join(run.tmp, "pot_kit")
    run.train(sword, 2, fresh=True)
    config = os.path.join(run.tmp, "pot_kit.json")
    with open(config, "w") as f:
        f.write('{"kit":"pot","natural_regen":true}')
    os.makedirs(ckpt)
    run.say("teach_potions.py, then a pot kit run from its policy")
    run.command([
        sys.executable, os.path.join(HERE, "teach_potions.py"), os.path.join(sword, "latest.pt"), os.path.join(ckpt, "latest.pt"),
        "--sim-config", config, "--sim-binary", run.sim_binary, "--port", str(run.port), "--device", "cpu",
        "--num-arenas", "16", "--rounds", "3", "--ticks", "8", "--steps", "2", "--batch", "64"], "teach_potions.py")
    teacher = shutil.copy(os.path.join(ckpt, "latest.pt"), os.path.join(run.tmp, "pot_teacher.pt"))
    out = run.train(ckpt, 4, fresh=False, extra=[
        "--kit", "pot", "--natural-regen", "--random-start-effects", "0.7", "--random-start-spent", "0.5", "--opponent-fraction", "0.5",
        "--scripted-opponent-prob", "1", "--keep-effects-checkpoint", teacher])
    _require(_last_update_in_log(out) == 4, "the pot run stopped early", out)
    _require('"random_start_effects":0.7' in out and '"random_start_spent":0.5' in out,
             "the sim did not receive --random-start-effects or --random-start-spent", out)
    probe = run.command([
        sys.executable, os.path.join(HERE, "probe_potions.py"), "--checkpoint", os.path.join(ckpt, "latest.pt"),
        "--sim-binary", run.sim_binary, "--port", str(run.port), "--ticks", "300", "--num-arenas", "10", "--sample", "--json"],
        "probe_potions.py")
    _require('"heals_per_min"' in probe and '"strength": 100.0' in probe, "no potion numbers, or no start effects", probe)
    run.say("      ok: trains with potions, and the probe reports them")


def check_kits(run: Runner) -> None:
    """The mace and crystal kits."""
    for kit in ("mace", "vanilla"):
        kit_ckpt = os.path.join(run.tmp, f"kit_{kit}")
        out = run.train(kit_ckpt, 4, fresh=True, extra=["--kit", kit])
        _require(_last_update_in_log(out) == 4, f"{kit} run stopped early", out)
        exp = run.export(os.path.join(kit_ckpt, "latest.pt"))
        _require(exp.returncode == 0, f"exporting a {kit} checkpoint failed", exp.stdout + exp.stderr)
    run.say("      ok: the mace and crystal kits train and export")


def check_curriculum(run: Runner) -> None:
    """Terrain amplitude ramp."""
    cur_ckpt = os.path.join(run.tmp, "cur")
    run.say("terrain curriculum run: amplitude ramp over 4 updates in 2 steps")
    cur = run.train(cur_ckpt, 6, fresh=True, extra=[
        "--terrain-curriculum-updates", "4", "--terrain-curriculum-stages", "2",
        "--terrain-max-amplitude", "3.0"])
    _require("terrain curriculum" in cur, "curriculum did not activate", cur)
    _require("sim relaunch" in cur, "curriculum never relaunched the sim at an amplitude step", cur)
    _require(_last_update_in_log(cur) == 6, f"curriculum run stopped early: {_last_update_in_log(cur)}", cur)
    run.say("      ok: terrain amplitude ramps up via sim relaunches, run completes")


def check_lstm(run: Runner) -> None:
    """The recurrent head."""
    lstm_ckpt = os.path.join(run.tmp, "lstm")
    run.say(f"LSTM run: --lstm fresh + resume + eval + live export -> {lstm_ckpt}")
    ls1 = run.train(lstm_ckpt, 4, fresh=True, extra=["--lstm", "--lstm-hidden", "16"])
    _require("head=lstm(16)" in ls1, "train.py did not report the recurrent head", ls1)
    _require(_last_update_in_log(ls1) == 4, f"lstm run stopped early: {_last_update_in_log(ls1)}", ls1)
    ls2 = run.train(lstm_ckpt, 8, fresh=False, extra=["--lstm", "--lstm-hidden", "16"])
    _require(re.search(r"resumed from .*at update=5", ls2) is not None,
             "lstm run did not resume at the right update", ls2)
    _require(_last_update_in_log(ls2) == 8, f"lstm resume stopped early: {_last_update_in_log(ls2)}", ls2)

    # resuming the same dir without --lstm (MLP head) must be rejected
    ls_mismatch = subprocess.run(
        [sys.executable, os.path.join(HERE, "train.py"), "--sim-binary", run.sim_binary,
         "--checkpoint-dir", lstm_ckpt, "--total-updates", "8", "--port", str(run.port), *COMMON_ARGS],
        cwd=HERE, capture_output=True, text=True, timeout=120)
    _require(ls_mismatch.returncode != 0 and "lstm" in (ls_mismatch.stdout + ls_mismatch.stderr).lower(),
             "resuming an --lstm checkpoint with the MLP head should have been rejected",
             ls_mismatch.stdout + ls_mismatch.stderr)

    run.evaluate(lstm_ckpt)
    ls_exp = run.export(os.path.join(lstm_ckpt, "latest.pt"))
    _require(ls_exp.returncode == 0,
             "export_model.py should export a recurrent checkpoint for live play",
             ls_exp.stdout + ls_exp.stderr)
    ls_spec_path = os.path.join(lstm_ckpt, "model", "spec.json")
    with open(ls_spec_path) as f:
        ls_spec = json.load(f)
    _require(ls_spec["arch"]["lstm_hidden"] == 16,
             f"exported spec.json has the wrong lstm_hidden: {ls_spec['arch']}", ls_exp.stdout)
    _require("lstm_h" in ls_spec["policy_outputs"] and "lstm_c" in ls_spec["policy_outputs"],
             f"exported spec.json policy_outputs missing lstm_h/lstm_c: {ls_spec['policy_outputs']}",
             ls_exp.stdout)
    # A policy without a memory gets one and trains on, with the losses and an
    # opponent that has none.
    given = os.path.join(run.tmp, "given-memory")
    pinned = os.path.join(given, "pinned")
    os.makedirs(pinned)
    run.train(given, 2, fresh=True)
    shutil.copy(os.path.join(given, "latest.pt"), os.path.join(pinned, "mlp.pt"))
    latest = os.path.join(given, "latest.pt")
    subprocess.run([sys.executable, os.path.join(HERE, "add_memory.py"), latest, latest, "--lstm-hidden", "16"],
                   check=True, cwd=HERE, timeout=120)
    ls3 = run.train(given, 4, fresh=False, extra=[
        "--lstm", "--lstm-hidden", "16", "--mirror-coef", "0.3", "--explore-chance", "0.03",
        "--opponent-fraction", "0.5", "--scripted-opponent-prob", "0", "--pinned-opponents", pinned,
        "--human-opponents", "0.5"])
    _require("at update=3" in ls3 and _last_update_in_log(ls3) == 4, "a policy given a memory did not train on", ls3)
    probe = subprocess.run(
        [sys.executable, os.path.join(HERE, "probe_human.py"), "--checkpoint", latest, "--sim-binary", run.sim_binary,
         "--port", str(run.port), "--ticks", "60", "--num-arenas", "4", "--json"],
        cwd=HERE, capture_output=True, text=True, timeout=120)
    _require(probe.returncode == 0, "probe_human.py failed on a policy with a memory", probe.stdout + probe.stderr)
    run.say("      ok: a policy with an LSTM trains, resumes, evaluates and exports; one without gets a "
          "memory and trains on (see tests/test_inference_server.py for the /act round-trip)")


def check_lstm_frame_stack(run: Runner) -> None:
    """--lstm with --frame-stack is refused at export."""
    both_ckpt = os.path.join(run.tmp, "both")
    both = run.train(both_ckpt, 2, fresh=True,
                          extra=["--lstm", "--lstm-hidden", "8", "--frame-stack", "2"])
    _require(_last_update_in_log(both) == 2, "combined lstm+frame-stack run stopped early", both)
    both_exp = run.export(os.path.join(both_ckpt, "latest.pt"))
    _require(both_exp.returncode != 0 and "combines" in (both_exp.stdout + both_exp.stderr),
             "export_model.py should still refuse combining --lstm with --frame-stack (untested "
             "live interaction)", both_exp.stdout + both_exp.stderr)
    run.say("      ok: combining --lstm with --frame-stack is still refused at export")


def check_shaping(run: Runner) -> None:
    """Reward shaping flags, league.py and probe_human.py."""
    shp_ckpt = os.path.join(run.tmp, "shape")
    run.say("reward shaping run: approach + aim + draw penalty")
    shp = run.train(shp_ckpt, 4, fresh=True, extra=[
        "--reward-approach-per-block", "0.05", "--reward-aim-bonus", "0.05",
        "--reward-draw-penalty", "2", "--reward-turn-penalty", "0.05",
        "--reward-turn-jerk-penalty", "0.02", "--reward-aim-error-penalty", "0.03",
        "--reward-swing-waste-penalty", "0.04", "--reward-fidget-penalty", "0.05",
        "--reward-combo-bonus", "0.3", "--reward-crit-bonus", "0.2", "--reward-deflect-bonus", "0.25", "--reward-free-hit-bonus", "0.35",
        "--reward-sprint-sweep-penalty", "0.01", "--reward-weak-hit-penalty", "0.08", "--reward-chase-sweep-bonus", "0.03", "--random-start-exchange", "0.45", "--reward-jump-penalty", "0.07",
        "--reward-strafe-bias-penalty", "0.06", "--attack-reach", "2.65", "--mirror-coef", "0.5",
        "--explore-chance", "0.01"])
    _require(_last_update_in_log(shp) == 4, f"shaping run stopped early: {_last_update_in_log(shp)}", shp)
    _require('"approach_per_block":0.05' in shp and '"aim_bonus":0.05' in shp
             and '"draw_penalty":2.0' in shp and '"turn_penalty":0.05' in shp
             and '"turn_jerk_penalty":0.02' in shp and '"aim_error_penalty":0.03' in shp
             and '"swing_waste_penalty":0.04' in shp and '"fidget_penalty":0.05' in shp
             and '"combo_bonus":0.3' in shp and '"crit_bonus":0.2' in shp and '"deflect_bonus":0.25' in shp
             and '"free_hit_bonus":0.35' in shp and '"sprint_sweep_penalty":0.01' in shp
             and '"weak_hit_penalty":0.08' in shp and '"chase_sweep_bonus":0.03' in shp and '"random_start_exchange":0.45' in shp
             and '"jump_penalty":0.07' in shp
             and '"strafe_bias_penalty":0.06' in shp and '"attack_reach":2.65' in shp, "the sim did not receive the shaping reward config", shp)
    run.say("      ok: shaping flags reach the sim and train")
    league = run.command([sys.executable, os.path.join(HERE, "league.py"), "--checkpoint-dir", shp_ckpt,
                   "--cycles", "2", "--exploiter-updates", "2", "--main-updates", "2", "--",
                   "--sim-binary", run.sim_binary, "--num-arenas", "16", "--rollout-len", "8", "--log-every", "1",
                   "--opponent-snapshot-every", "1", "--opponent-fraction", "0.5", "--device", "cpu"], "league.py")
    _require(sorted(os.listdir(os.path.join(shp_ckpt, "exploiters"))) == ["exploiter_01.pt", "exploiter_02.pt"]
             and _last_update_in_log(league) == 8 and "exploiter_02 " in league,
             "league.py should add two exploiters and train the main policy to update 8", league)
    run.say("      ok: league.py trains exploiters and the main policy against them")
    human = run.command([sys.executable, os.path.join(HERE, "probe_human.py"), "--sim-binary", run.sim_binary,
                  "--checkpoint-dir", shp_ckpt, "--num-arenas", "8", "--ticks", "200"], "probe_human.py")
    _require("facing_pct" in human and "human-like" in human, "probe_human.py printed no report", human)
    # Regression check for the pre-v10 mirrored enemy direction: the scripted
    # bot turns toward what it observes, so it only faces its enemy if the
    # sim's observation and its look direction agree.
    ref = float(re.search(r"^facing_pct\s+\S+\s+(\S+)", human, re.M).group(1))
    _require(ref > 75, f"the scripted bot faces its enemy only {ref}% of the time", human)
    run.say(f"      ok: probe_human.py reports in-match behaviour (scripted bot faces its enemy {ref:.0f}%)")


def check_pipeline(run: Runner) -> None:
    """--pipeline-rollout."""
    pipe_ckpt = os.path.join(run.tmp, "pipe")
    run.say(f"pipeline-rollout run: --pipeline-rollout fresh + resume + curriculum relaunch -> {pipe_ckpt}")
    pipe1 = run.train(pipe_ckpt, 4, fresh=True, extra=[
        "--pipeline-rollout", "--terrain-curriculum-updates", "3", "--terrain-curriculum-stages", "2",
        "--terrain-max-amplitude", "3.0"])
    _require("--pipeline-rollout" in pipe1, "train.py did not report pipelined rollout collection", pipe1)
    _require("sim relaunch" in pipe1, "pipelined run never hit the terrain-curriculum sim relaunch", pipe1)
    _require(_last_update_in_log(pipe1) == 4, f"pipeline run stopped early: {_last_update_in_log(pipe1)}", pipe1)
    pipe2 = run.train(pipe_ckpt, 8, fresh=False, extra=[
        "--pipeline-rollout", "--terrain-curriculum-updates", "3", "--terrain-curriculum-stages", "2",
        "--terrain-max-amplitude", "3.0"])
    _require(re.search(r"resumed from .*at update=5", pipe2) is not None,
             "pipeline-rollout run did not resume at the right update", pipe2)
    _require(_last_update_in_log(pipe2) == 8, f"pipeline resume stopped early: {_last_update_in_log(pipe2)}", pipe2)
    run.say("      ok: pipelined rollout collection trains, resumes, survives a mid-run sim relaunch")


# The longest first, so that no long one is left to run alone at the end.
CHECKS = [check_shaping, check_lstm, check_core, check_frame_stack, check_pipeline, check_kits, check_potions, check_pot, check_curriculum, check_lstm_frame_stack]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-binary", default=os.path.join(HERE, DEFAULT_SIM_BINARY))
    ap.add_argument("--keep", action="store_true", help="keep the temp checkpoint dir for inspection")
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 1) // 3)),
                    help="checks to run at the same time (default: a third of the cores, at most 4)")
    ap.add_argument("--port", type=int, default=9940, help="first of the UDP ports to use, one per check")
    args = ap.parse_args()

    sim_binary = os.path.abspath(args.sim_binary)
    if not os.path.isfile(sim_binary):
        print(f"FAIL: sim binary not found at {sim_binary}\n      build it: (cd ../sim && cargo build --release)")
        return 2

    tmp = tempfile.mkdtemp(prefix="rl-smoke-")
    failed = []
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            runs = {}
            for i, check in enumerate(CHECKS):
                run = Runner(sim_binary, tmp, args.port + i)
                runs[pool.submit(check, run)] = (check.__name__.removeprefix("check_"), run)
            for done in as_completed(runs):
                name, run = runs[done]
                print(f"[{name}]", *run.report, sep="\n", flush=True)
                if (error := done.exception()) is not None:
                    failed.append(name)
                    print(f"\n[{name}] FAILED: {error!r}" if not isinstance(error, SmokeFailure) else f"\n[{name}] FAILED: {error}")
        print(f"\nSMOKE FAILED: {', '.join(failed)}" if failed else "\nSMOKE OK - training loop is healthy")
        return 1 if failed else 0
    finally:
        if args.keep:
            print(f"(kept {tmp})")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
