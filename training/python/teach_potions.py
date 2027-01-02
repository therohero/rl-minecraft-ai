"""Teach a policy from a kit without potions to use them, before it trains in a kit
that has them.

The teacher is the policy itself with the scripted player's potion handling on top
(look down, throw, take the sword again). Its fighting half doesn't see the potions,
which would only confuse it. The copy plays real matches against the scripted
opponents and learns what the teacher would do in every situation it gets into
(DAgger), so it also learns to get back into the fight. It fights as before.

    python training/python/teach_potions.py sword.pt runs/x/latest.pt --sim-config pot.json

With --effects-only it leaves the healing to the policy. Set the sim config's
`random_start_effects` then, as few matches last until the effects run out.
"""

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import features
from env import DEFAULT_SIM_BINARY, SelfPlayArenaEnv
from evaluate import _sim_config_file, build_actions
from logging_setup import get_logger
from opponents import POTION_HABITS, SCRIPTED_STYLES, STRAFE_HABITS, ScriptedOpponent, potion_lesson, sword_back
from ppo_agent import ActorCritic, policy_from_state

log = get_logger(__name__)

PITCH, ATTACK, USE = 3, 1, 3  # the continuous action, and the buttons
MAX_RAW = 2.0  # tanh is flat beyond this, so a difference there means nothing
AIM_WEIGHT = 4.0  # a small error in a turn costs hits
DUE_SHARE = 0.2  # of every batch: ticks with a potion due, which are rare
SLIP_CHANCE = 1 / 600  # per tick, so about once per 30 seconds
FETCH_CHANCE = 1 / 30  # that fetching the sword back works, see `slip`
ONE = 1 / 16  # potion in the inventory block
RUNNING = {16: 0.5, 15: 0.5, 33: 0.25}  # strength II, speed II and regeneration as the policy sees them
AVERAGE = 0.9995  # per step: the copy is an average over about the last 2000
HOTKEY_GAP = 10  # ticks, `HOTKEY_MIN_GAP_TICKS` of azalea_bot


class HotkeyLimit:
    """Ignores a hotkey within `HOTKEY_GAP` ticks of the last one, like the live bot, which
    must not open its inventory all the time. The sim has no such limit, and a policy that
    never had to wait for its next potion took the sword again and started over."""

    def __init__(self, rows: int) -> None:
        self._wait = np.zeros(rows, dtype=int)

    def apply(self, obs: np.ndarray, actions: np.ndarray) -> None:
        """Changes the slot actions in place: to the selected slot, which does nothing."""
        hotkey = (actions[:, 9] >= features.HOTBAR_SLOTS) & (actions[:, 9] < features.HOTBAR_ACTION_DIM - 1)
        blocked = hotkey & (self._wait > 0)
        selected = np.rint(obs[:, features.SELF_SLOT] * (features.HOTBAR_SLOTS - 1))
        actions[:, 9] = np.where(blocked, selected, actions[:, 9])
        self._wait = np.where(hotkey & ~blocked, HOTKEY_GAP - 1, np.maximum(self._wait - 1, 0))


def without_potions(obs: torch.Tensor) -> torch.Tensor:
    """The same situation with nothing but the first hotbar slot. A fighter that never had
    potions is thrown off by seeing them: it won 50-64% with them in view and 89-96%
    without against the scripted players who rush, run or save."""
    at, bar = features.inventory_offset(), features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    obs = obs.clone()
    obs[:, [at + item - 1 for item in features.SPLASH_EFFECTS]] = 0.0
    obs[:, bar + 1 : bar + features.HOTBAR_SLOTS] = 0.0
    obs[:, features.OFF_HAND] = 0.0
    return obs


def with_effects(obs: torch.Tensor) -> torch.Tensor:
    """The same situation with strength, speed and regeneration running. A fighter that always
    had them hesitates and forgets to heal without them, and it must not renew them its own way."""
    obs = obs.clone()
    for item, effect in features.SPLASH_EFFECTS.items():
        if effect is not None:
            obs[:, features.effects_offset() + effect] = RUNNING[item]
            obs[:, features.inventory_offset() + item - 1] = 3 * ONE
    return obs


class SpentPotions:
    """Shows a policy fewer strength, speed and regeneration potions than it has, a random
    number per match and kind. Matches rarely last until they run out, and a policy that never
    saw that waited with an empty hand for a potion it didn't have. `withhold` its actions too:
    the sim still has the hidden ones, and a hotkey that brings them teaches to press it for nothing."""

    SOME, ALL = 0.3, 0.2  # share of the matches where some of them are gone, and all nine

    def __init__(self, rows: int, rng: np.random.Generator) -> None:
        self._items = [item for item, effect in features.SPLASH_EFFECTS.items() if effect is not None]
        self._rng, self._spent = rng, np.zeros((rows, len(self._items)), dtype=np.float32)
        self.restart(np.ones(rows, dtype=bool))

    def restart(self, rows: np.ndarray) -> None:
        """New numbers for `rows`."""
        kind = self._rng.random(len(self._spent))[:, None]
        some = self._rng.integers(0, 4, self._spent.shape)
        spent = np.where(kind < self.ALL, 3, np.where(kind < self.ALL + self.SOME, some, 0))
        self._spent = np.where(rows[:, None], spent * ONE, self._spent).astype(np.float32)

    def hide(self, obs: np.ndarray) -> np.ndarray:
        """`obs` with the spent ones gone. What is in the hotbar stays."""
        obs, bar = obs.copy(), features.hotbar_items(obs)
        for k, item in enumerate(self._items):
            at = features.inventory_offset() + item - 1
            there = (bar == item).sum(1) * ONE
            obs[:, at] = np.maximum(obs[:, at] - self._spent[:, k], np.minimum(there, obs[:, at]))
        return obs

    def withhold(self, seen: np.ndarray, actions: np.ndarray) -> None:
        """Turns hotkeys for a potion that is gone in `seen` into the selected slot, which does
        nothing, as in the game. In place."""
        for item in self._items:
            gone = (actions[:, 9] == features.HOTBAR_SLOTS + item) & (seen[:, features.inventory_offset() + item - 1] <= 0)
            actions[gone, 9] = np.rint(seen[gone, features.SELF_SLOT] * (features.HOTBAR_SLOTS - 1))


@torch.no_grad()
def teacher_actions(fighter: ActorCritic, obs: torch.Tensor, lesson: torch.Tensor, effects_only: bool = False) -> tuple:
    """`(raw continuous actions, button chances, slot chances)` the copy should have."""
    mean, _, buttons, slots, *_ = fighter(with_effects(obs) if effects_only else without_potions(obs))
    due, aiming, slot, use, pitch = lesson.unbind(-1)
    mean, chance, aiming = mean.clamp(-MAX_RAW, MAX_RAW), torch.sigmoid(buttons), aiming > 0.5
    limit = float(np.tanh(MAX_RAW))
    mean[:, PITCH] = torch.where(aiming, torch.atanh(pitch.clamp(-limit, limit)), mean[:, PITCH])
    chance[:, ATTACK] = torch.where(aiming, 0.0, chance[:, ATTACK])
    # A fighter that can heal keeps its own way of doing it.
    scripted = due > 0.5 if effects_only else torch.ones_like(aiming)
    chance[:, USE] = torch.where(scripted, use, chance[:, USE])
    wanted = F.one_hot(slot.long(), slots.shape[1]).to(slots.dtype)
    return mean, chance, torch.where(scripted[:, None], wanted, torch.softmax(slots, -1))


def slip(obs: np.ndarray, actions: np.ndarray, rng: np.random.Generator) -> None:
    """Now and then presses the hotkey of a potion or of the empty hand, or swap hands, with
    the sword still in hand, in place. That takes the sword off the hotbar, as a policy does
    by mistake once in a while, and the teacher never does, so the copy would not know how to
    get it back. Most tries to fetch it then fail, so that it also learns to do it when the
    sword has been gone for a while."""
    chance = rng.random(len(obs))
    key, lost = sword_back(obs)
    actions[lost & (actions[:, 9] == key) & (chance > FETCH_CHANCE), 9] = 0
    hit = (chance < SLIP_CHANCE) & (obs[:, features.SELF_SLOT] == 0) & (features.hotbar_items(obs)[:, 0] == features.SWORD)
    keys = [features.HOTBAR_SLOTS + item for item in (0, *features.SPLASH_EFFECTS)] + [features.HOTBAR_ACTION_DIM - 1]
    actions[hit, 9] = rng.choice(keys, hit.sum())


def due_by_step(lessons: torch.Tensor) -> list[torch.Tensor]:
    """The rows with a potion due, grouped by the slot action they need (all potion slots
    count as one). A copy that saw them as often as they happen never learned the rare ones,
    like fetching speed when only speed ran out."""
    step = torch.where(lessons[:, 0] > 0.5, lessons[:, 2], -1.0)
    step = torch.where((step > 0) & (step < features.HOTBAR_SLOTS), 1.0, step)
    return [torch.nonzero(step == s).flatten() for s in torch.unique(step).tolist() if s >= 0]


def copy_loss(out: tuple, mean: torch.Tensor, chance: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    own_mean, _, buttons, slots, *_ = out
    # Past MAX_RAW on the same side as the teacher is as good as on it.
    moves = F.smooth_l1_loss(own_mean.clamp(-MAX_RAW, MAX_RAW), mean, reduction="none", beta=0.1)
    # Without the clamp's dead gradient for an action stuck on the wrong side:
    moves = moves + 0.1 * (own_mean - mean).abs() * (own_mean.abs() > MAX_RAW) * (own_mean * mean < MAX_RAW)
    weight = moves.new_tensor([1.0, 1.0, AIM_WEIGHT, AIM_WEIGHT])
    return ((moves * weight).sum(-1).mean()
            + F.binary_cross_entropy_with_logits(buttons, chance, reduction="none").sum(-1).mean()
            + F.cross_entropy(slots, slot))


def teach(fighter: ActorCritic, env: SelfPlayArenaEnv, device: torch.device, rounds: int, ticks: int, steps: int,
          batch: int, lr: float, effects_only: bool = False, memory: int = 12) -> ActorCritic:
    """Returns the copy. Every round plays `ticks` ticks and takes `steps` steps on the last `memory` rounds."""
    student = copy.deepcopy(fighter).train()
    student.continuous_log_std.requires_grad_(False)
    # The last steps' weights are noisy enough to cost fights, their average isn't.
    average = torch.optim.swa_utils.AveragedModel(student, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(AVERAGE))
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=lr)
    foe = ScriptedOpponent(SCRIPTED_STYLES, STRAFE_HABITS, POTION_HABITS)
    n = env.num_arenas
    rng = np.random.default_rng(0)
    obs, seen, limit = env.reset(), [], HotkeyLimit(n)
    spent = SpentPotions(n, rng)
    for r in range(rounds):
        for group in opt.param_groups:
            group["lr"] = lr * (1.0 - 0.9 * r / rounds)
        # The teacher plays the first rounds and a few arenas throughout, so that good play is always in the data.
        teacher_plays = torch.arange(n, device=device) % 8 < (8 if r < 2 else 2)
        rows, lessons = [], []
        for _ in range(ticks):
            seen_obs = spent.hide(obs[0::2]) if effects_only else obs[0::2]
            mine = torch.as_tensor(seen_obs).to(device)
            lesson = torch.from_numpy(potion_lesson(seen_obs, not effects_only)).to(device)
            mean, chance, slot = teacher_actions(fighter, mine, lesson, effects_only)
            with torch.no_grad():
                own = student.act(mine)
            out = {
                "squashed_cont": torch.where(teacher_plays[:, None], torch.tanh(mean), own["squashed_cont"]),
                "binary_action": torch.where(teacher_plays[:, None], torch.bernoulli(chance), own["binary_action"]),
                "slot_action": torch.where(teacher_plays, torch.multinomial(slot, 1)[:, 0], own["slot_action"]),
            }
            rows.append(mine)
            lessons.append(lesson)
            actions = np.zeros((2 * n, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
            actions[0::2], actions[1::2] = build_actions(out, n), foe.actions(obs[1::2])
            slip(seen_obs, actions[0::2], rng)
            if effects_only:
                spent.withhold(seen_obs, actions[0::2])
            limit.apply(seen_obs, actions[0::2])
            obs, _, done, _ = env.step(actions)
            spent.restart(done[0::2].astype(bool))
        seen = [*seen, (torch.cat(rows), torch.cat(lessons))][-memory:]
        all_obs, all_lessons = (torch.cat(x) for x in zip(*seen))
        due, by_step = torch.nonzero(all_lessons[:, 0] > 0.5).flatten(), due_by_step(all_lessons)
        total = 0.0
        for _ in range(steps):
            pick = torch.randint(len(all_obs), (batch,), device=device)
            for i, rows_of_step in enumerate(by_step):
                k = int(batch * DUE_SHARE) // len(by_step)
                pick[i * k : (i + 1) * k] = rows_of_step[torch.randint(len(rows_of_step), (k,), device=device)]
            loss = copy_loss(student(all_obs[pick]), *teacher_actions(fighter, all_obs[pick], all_lessons[pick], effects_only))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            average.update_parameters(student)
            total += loss.detach()
        if r % 10 == 9 or r == rounds - 1:
            throws = lessons[-1].new_tensor([]) if not len(due) else all_lessons[due][:, 3] > 0.5
            with torch.no_grad():
                _, _, buttons, slots, *_ = student(all_obs[due])
            right = (slots.argmax(-1) == all_lessons[due][:, 2]) & (buttons[:, USE] > 0)
            log.info("round %d/%d: loss %.3f, potion due in %.1f%% of the ticks, %.0f%% of the throws right", r + 1, rounds,
                     float(total) / steps, 100 * len(due) / len(all_obs), 100 * float(right[throws].float().mean()) if len(due) else 0)
    return average.module.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--sim-config", required=True, help="JSON sim config with the kit to learn")
    ap.add_argument("--sim-binary", default=DEFAULT_SIM_BINARY)
    ap.add_argument("--effects-only", action="store_true",
                    help="for a policy that already heals: only teach it to renew strength, speed and regeneration")
    ap.add_argument("--num-arenas", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--ticks", type=int, default=32, help="played per round")
    ap.add_argument("--steps", type=int, default=48, help="training steps per round")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--port", type=int, default=9997)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.old, map_location="cpu", weights_only=False)
    features.require_current_obs(ckpt, args.old)
    if ckpt.get("frame_stack", 1) != 1 or (ckpt.get("arch") or {}).get("lstm_hidden"):
        raise SystemExit("only a policy without --frame-stack and without a memory can be taught")
    config, owned = _sim_config_file(args.old, args.sim_config, None)
    started, env = time.monotonic(), None
    try:
        env = SelfPlayArenaEnv(num_arenas=args.num_arenas, sim_binary=args.sim_binary, port=args.port, sim_config_path=config, seed=args.seed)
        device = torch.device(args.device)
        fighter = policy_from_state(ckpt["model_state_dict"]).to(device).eval()
        student = teach(fighter, env, device, args.rounds, args.ticks, args.steps, args.batch, args.lr, args.effects_only)
    finally:
        if env is not None:
            env.close()
        if owned:
            os.unlink(config)
    # The optimizer's momentum belongs to the old weights.
    out = {k: v for k, v in ckpt.items() if k != "optimizer_state_dict"}
    torch.save({**out, "model_state_dict": {k: v.cpu() for k, v in student.state_dict().items()}}, args.new)
    log.info("wrote %s after %.0f s", args.new, time.monotonic() - started)


if __name__ == "__main__":
    main()
