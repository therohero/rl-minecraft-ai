"""Playing matches for a training run: `RolloutCollector` fills a `RolloutBuffer` with
what the policy did, and the two `*Rollouts` classes decide when it does."""

import queue
import threading
from dataclasses import dataclass, field

import numpy as np
import torch

import features
from frame_stack import FrameStacker
from logging_setup import get_logger
from opponents import MatchOpponents, OpponentPool, opponent_slot_mask
from ppo_agent import ActorCritic, RolloutBuffer
from sim_runner import SimRunner

log = get_logger(__name__)


def build_actions(act_out: dict, num_slots: int) -> np.ndarray:
    """Turns the policy output into a `[num_slots, ACTION_FLOATS_PER_SLOT]`
    float32 array, one `[move_x, move_z, yaw_delta, pitch_delta, jump, attack,
    sprint, use_item, sneak, held_slot]` row per slot - the exact flat wire
    form `env.step` sends to the Rust sim. All vectorized numpy over the whole
    batch.
    """
    squashed = act_out["squashed_cont"].cpu().numpy()
    binary = act_out["binary_action"].cpu().numpy()
    slot = act_out["slot_action"].cpu().numpy()

    max_look_delta = features.active_constants().max_look_delta
    rows = np.empty((num_slots, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
    rows[:, 0] = squashed[:, 0]  # move_x
    rows[:, 1] = squashed[:, 1]  # move_z
    rows[:, 2] = squashed[:, 2] * max_look_delta  # yaw_delta
    rows[:, 3] = squashed[:, 3] * max_look_delta  # pitch_delta
    b = features.BINARY_ACTION_DIM
    rows[:, 4 : 4 + b] = binary  # jump, attack, sprint, use_item, sneak (0.0/1.0 samples)
    rows[:, 4 + b] = slot  # held-slot action: 0..8 select, 9..25 hotkey item id (a-9)
    return rows  # ndarray [num_slots, ACTION_FLOATS_PER_SLOT]; env.step consumes it without a copy


def act_for(model: ActorCritic, obs: torch.Tensor, hidden, live: np.ndarray) -> dict:
    """`model.act`, computed only for the `live` slots. Opponents play the others and
    those never train, so their lines (and their LSTM state) are left 0."""
    if live.all():
        return model.act(obs, hidden)
    rows = torch.as_tensor(np.nonzero(live)[0])
    out = model.act(obs[rows], None if hidden is None else tuple(x[:, rows] for x in hidden))
    state = out.pop("hidden")
    full = {key: part.new_zeros((len(live), *part.shape[1:])).index_copy_(0, rows, part) for key, part in out.items()}
    if state is not None:
        state = tuple(x.new_zeros((1, len(live), x.shape[2])).index_copy_(1, rows, x) for x in state)
    return {**full, "hidden": state}


def _forget(hidden, dones: np.ndarray):
    """The LSTM state with that of the slots whose match ended zeroed."""
    if hidden is None:
        return None
    keep = torch.as_tensor(~np.asarray(dones, dtype=bool), dtype=torch.float32).view(1, -1, 1)
    return (hidden[0] * keep, hidden[1] * keep)


@dataclass
class Rollout:
    """What the training loop needs to know about a rollout, besides the buffer."""

    amplitude: float  # of the terrain it was played on
    env_steps: int = 0
    last_value: torch.Tensor | None = None  # of the state after the last tick
    sample_mask: torch.Tensor | None = None  # slots that train, `None` = all
    returns: list = field(default_factory=list)  # of the learner's finished matches
    matches: int = 0
    wins: int = 0
    scripted_matches: int = 0
    scripted_wins: int = 0


class RolloutCollector:
    """Plays the policy, and the opponents of `--opponent-fraction` of the arenas, tick by
    tick. Owns all the state of the running matches."""

    def __init__(self, args, sim: SimRunner, model: ActorCritic, pool: OpponentPool) -> None:
        self._rollout_len, self._obs_noise = args.rollout_len, args.obs_noise
        self._sim, self._model = sim, model
        # Held for every pass through `model`, as `--pipeline-rollout` gets new weights
        # from another thread, see `set_weights`.
        self._model_lock = threading.Lock()
        self._rng = np.random.default_rng(args.seed)

        env = sim.env
        self._slots, self._per_arena = env.num_slots, env.players_per_arena
        arenas = self._slots // self._per_arena
        self._opponent_arenas = int(round(arenas * args.opponent_fraction))
        # Team B of these arenas; everybody else is the live policy.
        self._opponent_slots = np.nonzero(~opponent_slot_mask(arenas, self._per_arena, args.opponent_fraction))[0]
        if self._opponent_slots.size:
            log.info(
                "opponent league: %d/%d arenas play the learner vs an opponent (%d opponent slots); "
                "pool size %d, snapshot every %d updates, scripted-opponent prob %.2f",
                self._opponent_arenas, arenas, self._opponent_slots.size,
                args.opponent_pool_size, args.opponent_snapshot_every, args.scripted_opponent_prob,
            )
        else:
            log.info("opponent league disabled (--opponent-fraction 0) - pure self-play")
        self._opponents = MatchOpponents(
            pool, self._rng, args.scripted_opponent_prob, self._opponent_arenas, self._per_arena // 2, build_actions,
            human_share=args.human_opponents,
        )

        frames = max(1, args.frame_stack)
        self._stacker = FrameStacker(self._slots, features.OBS_DIM, frames) if frames > 1 else None
        self._episode_return = np.zeros(self._slots, dtype=np.float32)
        self._start_matches()

    def set_weights(self, model: ActorCritic) -> None:
        """Plays like `model` from now on."""
        if model is not self._model:
            with self._model_lock:
                self._model.load_state_dict(model.state_dict())

    def collect(self, buffer: RolloutBuffer, update: int) -> Rollout:
        """Fills the empty `buffer` with the rollout for `update`."""
        if self._sim.follow_curriculum(update):
            self._start_matches()
            self._opponents.restart()
        rollout = Rollout(amplitude=self._sim.amplitude)
        trained = np.ones(self._slots, dtype=bool)
        # What the truncated backpropagation through time replays from.
        buffer.set_init_hidden(self._hidden)
        for _ in range(self._rollout_len):
            trained &= self._tick(buffer, rollout)
        with self._model_lock, torch.no_grad():
            *_, rollout.last_value, _ = self._model.forward(self._obs, self._hidden)
        rollout.sample_mask = None if trained.all() else torch.as_tensor(trained)
        return rollout

    def _start_matches(self) -> None:
        self._see(self._sim.env.reset(), None)
        self._hidden = self._model.zero_hidden(self._slots)
        self._episode_return[:] = 0.0

    def _see(self, frame: np.ndarray, dones: np.ndarray | None) -> None:
        """Takes in the next observations, `dones` = `None` when all matches are new.
        `_frame` is the plain one, whose columns the scripted opponents know; `_obs` is what
        the policy sees, the last `--frame-stack` of them."""
        if self._obs_noise > 0.0:
            frame = frame + self._rng.normal(0.0, self._obs_noise, frame.shape).astype(np.float32)
        self._frame = frame
        if self._stacker is None:
            self._obs = torch.as_tensor(frame)
        else:
            self._obs = torch.as_tensor(self._stacker.reset(frame) if dones is None else self._stacker.push(frame, dones))

    def _tick(self, buffer: RolloutBuffer, rollout: Rollout) -> np.ndarray:
        """One tick in every arena. Returns which slots the live policy played."""
        live, theirs = np.ones(self._slots, dtype=bool), self._opponent_slots
        if theirs.size:
            live[theirs] = ~self._opponents.controlled()
        with self._model_lock:
            out = act_for(self._model, self._obs, self._hidden, live)
        actions = build_actions(out, self._slots)
        if theirs.size:
            opponent_actions = actions[theirs]
            self._opponents.act(self._obs[theirs], self._frame[theirs], opponent_actions)
            actions[theirs] = opponent_actions

        frame, rewards, dones, info = self._sim.env.step(actions)
        rollout.env_steps += self._slots
        self._hidden = _forget(out["hidden"], dones)
        buffer.add(
            obs=self._obs,
            raw_cont=out["raw_cont"],
            binary_action=out["binary_action"],
            slot_action=out["slot_action"],
            logprob=out["logprob"],
            reward=rewards,
            done=dones,
            value=out["value"],
        )
        self._episode_return += rewards
        if dones.any():
            self._count_finished(rollout, dones, np.asarray(info["won"]), live)
        self._see(frame, dones)
        return live

    def _count_finished(self, rollout: Rollout, dones: np.ndarray, won: np.ndarray, live: np.ndarray) -> None:
        finished = np.nonzero(dones)[0]
        learners = finished[live[finished]]
        rollout.returns.extend(self._episode_return[learners].tolist())
        self._episode_return[finished] = 0.0
        rollout.matches += learners.size
        rollout.wins += int(np.count_nonzero(won[learners]))
        # The learner's first slot in every opponent arena that just finished.
        arenas = np.nonzero(dones[: self._opponent_arenas * self._per_arena : self._per_arena])[0]
        if arenas.size:
            beaten = won[arenas * self._per_arena].astype(bool)
            scripted = self._opponents.scripted_arenas()[arenas]
            rollout.scripted_matches += int(scripted.sum())
            rollout.scripted_wins += int(beaten[scripted].sum())
            self._opponents.finish(arenas, beaten)


class InlineRollouts:
    """Plays each rollout when the training loop asks for it."""

    def __init__(self, collector: RolloutCollector, new_buffer) -> None:
        self._collector, self._buffer = collector, new_buffer()

    def next(self, update: int) -> tuple[RolloutBuffer, Rollout]:
        self._buffer.reset()
        return self._buffer, self._collector.collect(self._buffer, update)

    def give_back(self, buffer: RolloutBuffer) -> None:
        """The training loop is done with `buffer`."""

    def stop(self) -> None:
        pass


class BackgroundRollouts:
    """`--pipeline-rollout`: a thread plays the next rollout during the update on the last
    one. Two buffers go back and forth, so it is never more than one rollout ahead."""

    def __init__(self, collector: RolloutCollector, new_buffer, sim: SimRunner, first_update: int, last_update: int) -> None:
        self._collector, self._sim = collector, sim
        self._updates = range(first_update, last_update + 1)
        self._stopping = threading.Event()
        self._free: queue.Queue = queue.Queue()
        self._ready: queue.Queue = queue.Queue()
        for _ in range(2):
            self._free.put(new_buffer())
        self._thread = threading.Thread(target=self._work, name="rollout-collector", daemon=True)
        self._thread.start()
        log.info(
            "--pipeline-rollout: collecting each rollout on a background thread, overlapped with the previous update"
        )

    def _work(self) -> None:
        for update in self._updates:
            buffer = self._free.get()
            if buffer is None or self._stopping.is_set():
                return
            buffer.reset()
            try:
                self._ready.put((update, buffer, self._collector.collect(buffer, update)))
            except BaseException as error:  # noqa: BLE001 - raised again by `next`
                self._ready.put(error)
                return

    def next(self, update: int) -> tuple[RolloutBuffer, Rollout]:
        item = self._ready.get()
        if isinstance(item, BaseException):
            raise item
        got, buffer, rollout = item
        assert got == update, f"pipeline desync: expected update {update}, got {got}"
        return buffer, rollout

    def give_back(self, buffer: RolloutBuffer) -> None:
        self._free.put(buffer)

    def stop(self) -> None:
        """Ends the thread, and the sim with it: it may be waiting for the sim's answer, or
        for a buffer that never comes."""
        self._stopping.set()
        self._free.put(None)
        try:
            self._sim.stop()
        except Exception:
            log.warning("error closing environment while stopping the rollout collector", exc_info=True)
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            log.warning("rollout collector thread did not stop within 10s")
