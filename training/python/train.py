"""Self-play PPO training loop for the vanilla-authentic Minecraft PvP bot.

Launches the Rust simulation backend as a subprocess, connects over UDP
(binary datagrams - see env.py / sim/src/protocol.rs), and trains a single
shared policy that controls every player slot on both teams in every arena
(self-play falls out for free because observations are always
self/team-relative - see features.py). Supports 1v1 (the default) and NvN
team fights via --team-size.

Run with defaults (1v1):
    python train.py

Run a 2v2:
    python train.py --team-size 2 --fresh

Everything is uncoupled from real time: the sim never sleeps, and this
loop pulls state batches as fast as the sim + this process can produce
and consume them.

To stop pure self-play converging to an equilibrium only a copy of itself
can't punish, `--opponent-fraction` of the arenas instead pit the learner
against an opponent drawn from `opponents.py` - a rolling pool of frozen
policy snapshots plus a fixed scripted heuristic bot - with those slots
masked out of the PPO update. `win_vs_scripted` in the progress log is a
non-circular strength signal.
"""

import os
import random
import signal
import time

import numpy as np
import torch

import features
from checkpoints import load_teacher, resume, save_checkpoint, wipe_checkpoints
from device import resolve_device
from logging_setup import get_logger, paint
from metrics import MetricsWriter
from opponents import OpponentPool
from ppo_agent import ActorCritic, RolloutBuffer, mirrored_state_after, ppo_update
from rollout import BackgroundRollouts, InlineRollouts, Rollout, RolloutCollector
from sim_runner import SimRunner
from train_options import detect_cpu_count, parse_args

log = get_logger(__name__)


def _fmt_count(n: float) -> str:
    """Abbreviate a step/sample count for the progress line (2453000 -> '2.45M')."""
    if not np.isfinite(n):
        return "?"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(int(n))


def _rate_color(rate: float) -> str:
    """green/yellow/red for a win-rate-like fraction in [0, 1]."""
    if not np.isfinite(rate):
        return "white"
    if rate >= 0.5:
        return "green"
    if rate >= 0.35:
        return "yellow"
    return "red"


def _format_progress_line(
    *, update, total_env_steps, sps, avg_return, win_rate, vs_scripted,
    scripted_matches, stats, entropy_coef, lr_now,
) -> str:
    """One colored, aligned line summarizing a PPO update: headline metrics
    (return/win rates), then PPO loss diagnostics, then schedule state -
    dimmed so the headline numbers are what catches the eye scrolling by."""
    return_color = "white" if not np.isfinite(avg_return) else ("green" if avg_return >= 0 else "red")
    return_str = paint(return_color, f"{avg_return:+.2f}")
    win_str = paint(_rate_color(win_rate), f"{win_rate * 100:.0f}%")
    vs_scripted_str = paint(_rate_color(vs_scripted), f"{vs_scripted * 100:.0f}%")
    headline = (
        f"update={update} env_steps={_fmt_count(total_env_steps)} "
        f"steps/sec={paint('cyan', f'{sps:.0f}')} avg_return={return_str} "
        f"win={win_str} vs_scripted={vs_scripted_str} (n={scripted_matches})"
    )
    diagnostics = paint(
        "white",
        f"pol_loss={stats['policy_loss']:.4f} val_loss={stats['value_loss']:.4f} "
        f"entropy={stats['entropy']:.3f} kl={stats['approx_kl']:.4f} "
        f"clip={stats['clip_frac'] * 100:.0f}%",
        dim=True,
    )
    schedule = paint("white", f"entropy_coef={entropy_coef:.5f} lr={lr_now:.2e}", dim=True)
    sep = paint("white", "|", dim=True)
    return f"{headline} {sep} {diagnostics} {sep} {schedule}"


class Progress:
    """Adds up the rollouts between two progress lines."""

    def __init__(self) -> None:
        self.env_steps, self._since = 0, time.time()
        self._clear()

    def _clear(self) -> None:
        self.returns: list = []
        self.matches = self.wins = self.scripted_matches = self.scripted_wins = 0

    def add(self, rollout: Rollout) -> None:
        self.env_steps += rollout.env_steps
        self.returns.extend(rollout.returns)
        self.matches += rollout.matches
        self.wins += rollout.wins
        self.scripted_matches += rollout.scripted_matches
        self.scripted_wins += rollout.scripted_wins
        self.amplitude = rollout.amplitude

    def report(self, update: int, stats: dict, entropy_coef: float, lr: float, metrics: MetricsWriter) -> None:
        """Logs the progress line and the metrics row, and starts counting again."""
        sps = self.env_steps / (time.time() - self._since)
        avg_return = np.mean(self.returns) if self.returns else float("nan")
        win_rate = self.wins / self.matches if self.matches else float("nan")
        vs_scripted = self.scripted_wins / self.scripted_matches if self.scripted_matches else float("nan")
        log.info("%s", _format_progress_line(
            update=update, total_env_steps=self.env_steps, sps=sps, avg_return=avg_return, win_rate=win_rate,
            vs_scripted=vs_scripted, scripted_matches=self.scripted_matches, stats=stats,
            entropy_coef=entropy_coef, lr_now=lr,
        ))
        if metrics.active:
            metrics.log(update, {
                "env_steps": self.env_steps,
                "steps_per_sec": sps,
                "avg_return": avg_return,
                "win_rate": win_rate,
                "win_vs_scripted": vs_scripted,
                "vs_scripted_matches": self.scripted_matches,
                **{k: stats[k] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")},
                "entropy_coef": entropy_coef,
                "lr": lr,
                "terrain_amplitude": self.amplitude,
            })
        self._clear()


def _metrics_writer(args) -> MetricsWriter:
    def place(value: str | None, name: str) -> str | None:
        return os.path.join(args.checkpoint_dir, name) if value == "AUTO" else value

    return MetricsWriter(csv_path=place(args.metrics_csv, "metrics.csv"), tensorboard_dir=place(args.tensorboard, "tb"))


class Trainer:
    """One training run: `setup`, `train`, and `close` however it ended."""

    def __init__(self, args) -> None:
        self.args = args
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        cpu = detect_cpu_count() or 4
        self.rollout_threads = args.torch_threads if args.torch_threads > 0 else min(4, max(1, cpu - 1))
        self.update_threads = args.update_threads if args.update_threads > 0 else min(8, max(1, cpu - 2))
        torch.set_num_threads(self.rollout_threads)
        self.device = resolve_device(args.device)
        # torch.set_num_threads is a no-op for GPU kernels; only flip it on CPU.
        self.switch_threads = self.device.type == "cpu" and self.update_threads != self.rollout_threads
        log.info(
            "device=%s rollout torch_threads=%d, PPO-update torch_threads=%d%s",
            self.device, self.rollout_threads, self.update_threads,
            "" if self.switch_threads else " (not switched: GPU or same count)",
        )
        self.sim = SimRunner(args)
        self.metrics = _metrics_writer(args)
        self.model = self.optimizer = self.rollouts = None
        self.last_update = self.last_saved = 0
        self.mirror_hidden = None  # see `mirrored_state_after`

    def setup(self) -> None:
        """Starts the sim and gets the policy, its teachers and its opponents ready."""
        args, env = self.args, self.sim.start()
        # The sim's handshake sets the observation's size, so it is only known now.
        frame_stack = max(1, args.frame_stack)
        self.obs_dim = features.OBS_DIM * frame_stack
        self.lstm_hidden = args.lstm_hidden if args.lstm else 0
        log.info(
            "kit=%s, %dv%d, %d policy slots, obs_dim=%d (base %d x frame_stack %d), "
            "held-slot classes=%d (%d select + %d hotkey), head=%s",
            env.kit, env.team_size, env.team_size, env.num_slots, self.obs_dim, features.OBS_DIM, frame_stack,
            features.HOTBAR_ACTION_DIM, features.HOTBAR_SLOTS, features.ITEM_COUNT,
            f"lstm({self.lstm_hidden})" if self.lstm_hidden else "mlp",
        )
        self.model = self._new_policy().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        if args.fresh:
            removed = wipe_checkpoints(args.checkpoint_dir)
            log.info("--fresh given - deleted %d checkpoint file(s) in %s, starting from scratch",
                     removed, args.checkpoint_dir)
            self.start_update = 1
        else:
            self.start_update = resume(args.checkpoint_dir, self.model, self.optimizer, frame_stack)
        self.style = load_teacher(args.style_checkpoint, "--style-checkpoint", self.device)
        self.effects_teacher = load_teacher(args.keep_effects_checkpoint, "--keep-effects-checkpoint", self.device)

        player = self._playing_policy()
        self.pool = OpponentPool(
            capacity=args.opponent_pool_size,
            snapshot_dir=os.path.join(args.checkpoint_dir, "league"),
            pinned_dir=args.pinned_opponents,
        )
        if not args.fresh:
            self.pool.load()
        self.collector = RolloutCollector(args, self.sim, player, self.pool)
        self.progress = Progress()
        if args.pipeline_rollout:
            self.rollouts = BackgroundRollouts(
                self.collector, self._new_buffer, self.sim, self.start_update, args.total_updates)
        else:
            self.rollouts = InlineRollouts(self.collector, self._new_buffer)

    def _new_policy(self) -> ActorCritic:
        return ActorCritic(
            self.obs_dim, hidden_size=self.args.hidden_size, num_layers=self.args.num_layers,
            slot_dim=features.HOTBAR_ACTION_DIM, lstm_hidden=self.lstm_hidden,
        )

    def _new_buffer(self) -> RolloutBuffer:
        return RolloutBuffer(
            self.args.rollout_len, self.sim.env.num_slots, self.obs_dim, torch.device("cpu"), lstm_hidden=self.lstm_hidden
        )

    def _playing_policy(self) -> ActorCritic:
        """The policy that plays the rollouts, always on the CPU.

        The network is small and every tick waits for the sim anyway, so on a GPU the copies
        back and forth each tick would cost more than it saves; the whole rollout is copied
        there at once before the update, where the large minibatches do gain from it. On the
        CPU it is the trained model itself, except with `--pipeline-rollout`, which plays
        while the update changes that one."""
        model, player = self.model, self.model
        if self.device.type != "cpu" or self.args.pipeline_rollout:
            player = self._new_policy()
            player.load_state_dict(model.state_dict())
        if self.args.compile_policy:
            # Only `forward`, in place: `act()` and `evaluate()` go through it, and the model
            # stays a plain ActorCritic for the optimizer and the checkpoints.
            log.info("--compile: compiling the policy forward - the first update will be slow")
            for policy in {id(p): p for p in (model, player)}.values():
                policy.forward = torch.compile(policy.forward, mode="reduce-overhead")
        return player

    def train(self) -> None:
        args = self.args
        for update in range(self.start_update, args.total_updates + 1):
            buffer, rollout = self.rollouts.next(update)
            self.progress.add(rollout)

            # Explore a lot early on, and commit to a decisive strategy later.
            done = min(update / args.total_updates, 1.0)
            entropy_coef = args.entropy_coef_start + (args.entropy_coef_end - args.entropy_coef_start) * done
            lr = args.lr * (1.0 - done) if args.anneal_lr else args.lr
            stats = self._learn(buffer, rollout, entropy_coef, lr)
            self.collector.set_weights(self.model)
            self.rollouts.give_back(buffer)

            if args.opponent_snapshot_every > 0 and update % args.opponent_snapshot_every == 0:
                self._add_opponent(update)
            if not np.isfinite(stats["policy_loss"]) or not np.isfinite(stats["value_loss"]):
                log.error(
                    "non-finite loss detected at update=%d (policy_loss=%s, value_loss=%s) - "
                    "training has likely diverged; stopping so you can inspect the last checkpoint",
                    update, stats["policy_loss"], stats["value_loss"],
                )
                break
            self.last_update = update
            if update % args.log_every == 0:
                self.progress.report(update, stats, entropy_coef, lr, self.metrics)
            if update % args.checkpoint_every == 0:
                self._save()

    def _learn(self, buffer: RolloutBuffer, rollout: Rollout, entropy_coef: float, lr: float) -> dict:
        """One PPO update on the rollout. Returns its statistics."""
        args = self.args
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        buffer = buffer.to(self.device)
        # The sim is idle now, so the update gets most of the cores.
        if self.switch_threads:
            torch.set_num_threads(self.update_threads)
        try:
            advantages, returns = buffer.compute_gae(rollout.last_value.to(self.device), args.gamma, args.gae_lambda)
            stats = ppo_update(
                self.model,
                self.optimizer,
                buffer,
                advantages,
                returns,
                epochs=args.ppo_epochs,
                minibatch_size=args.minibatch_size,
                entropy_coef=entropy_coef,
                clip_ratio=args.clip_ratio,
                value_coef=args.value_coef,
                max_grad_norm=args.max_grad_norm,
                sample_mask=rollout.sample_mask,
                mirror_coef=args.mirror_coef,
                mirror_hidden=self.mirror_hidden,
                explore_chance=args.explore_chance,
                style=self.style,
                style_coef=args.style_coef,
                effects_teacher=self.effects_teacher,
                effects_coef=args.keep_effects_coef,
            )
            if self.model.recurrent and args.mirror_coef:
                self.mirror_hidden = mirrored_state_after(self.model, buffer, self.mirror_hidden)
            return stats
        finally:
            if self.switch_threads:
                torch.set_num_threads(self.rollout_threads)

    def _add_opponent(self, update: int) -> None:
        """Puts the policy as it is now into the opponent pool."""
        pool = self.pool
        pool.add_snapshot(self.model)
        log.info("added policy snapshot to opponent pool (update=%d, pool size=%d)", update, len(pool))

        def rates(losses: dict) -> str:
            return ", ".join(f"{name} {100 * (1 - loss):.0f}%" for name, loss in losses.items())

        if pool.pinned_loss:
            log.info("win rate against each pinned opponent: %s", rates(pool.pinned_loss))
        if self.progress.scripted_matches:
            log.info("win rate against each scripted style: %s", rates(pool.scripted_loss))

    def _save(self) -> None:
        save_checkpoint(self.model, self.optimizer, self.last_update, self.args.checkpoint_dir, self.sim.env,
                        self.args.keep_checkpoints)
        self.last_saved = self.last_update

    def close(self) -> None:
        """Saves what the run has learned since the last checkpoint and ends the sim. Runs on
        every way out (finished, Ctrl+C, a crash), so Ctrl+C is always safe; a second one is
        ignored meanwhile, or it could skip the save or leave the sim running."""
        try:
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            previous = None  # not the main thread (shouldn't happen here)
        try:
            if self.rollouts is not None:
                self.rollouts.stop()
            if self.last_update > self.last_saved:
                log.info("saving checkpoint at update=%d before exit", self.last_update)
                try:
                    self._save()
                except Exception:
                    log.exception("could not save the exit checkpoint")
            self.sim.close()
            self.metrics.close()
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    log.info("seeded Python/NumPy/Torch RNGs with --seed=%d", seed)


def main() -> None:
    args = parse_args(__doc__)
    if args.seed is not None:
        _seed_everything(args.seed)
    trainer = Trainer(args)
    try:
        trainer.setup()
        trainer.train()
    except KeyboardInterrupt:
        log.warning("interrupted by user, shutting down cleanly")
    except (ConnectionError, FileNotFoundError) as e:
        # A user-fixable environment problem (sim binary missing, port taken,
        # sim died on startup) - the message says what to do; a Python
        # traceback would just be noise.
        log.error("could not start training: %s", e)
        raise
    except Exception:
        log.exception("training loop crashed with an unhandled exception")
        raise
    finally:
        trainer.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # A Ctrl+C that landed outside main()'s own handler (e.g. right at
        # startup, or a second one during shutdown) - main() has already run
        # its finally block, so just exit quietly without a traceback.
        raise SystemExit(130)
    except (ConnectionError, FileNotFoundError):
        # Already logged with a clear, actionable message by main().
        raise SystemExit(1)
