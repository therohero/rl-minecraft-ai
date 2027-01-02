"""A compact PPO implementation (actor-critic, GAE, clipped surrogate loss)
for the PvP arena. One network instance controls every player-slot in
every arena simultaneously - since observations are self/team-relative,
this single shared policy IS the self-play opponent, no separate process
or league needed.

Action head layout:
  - 4 continuous dims (move_x, move_z, yaw_delta, pitch_delta): Gaussian
    with state-independent learned log-std, squashed through tanh to [-1, 1].
  - 5 binary dims (jump, attack, sprint, use_item, sneak): independent
    Bernoulli via sigmoid logits.
  - 1 categorical dim (`HOTBAR_ACTION_DIM` classes): select one of the 9
    hotbar slots, or hotkey a `kit::Item` into the selected slot. Changing the
    held item on the same tick as `attack` triggers the vanilla attribute-swap
    bug.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Distribution, Normal

import features
from features import OBS_DIM, CONTINUOUS_ACTION_DIM, BINARY_ACTION_DIM, HOTBAR_ACTION_DIM

# Every distribution here is fed values we constructed ourselves (a fresh
# sample, or a stored action being re-evaluated), so the per-call argument /
# sample validation is pure overhead on the rollout hot path.
Distribution.set_default_validate_args(False)

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

# Default trunk width / depth - a balanced default: enough capacity for
# nuanced combat, still small enough that CPU rollout collection stays
# latency-bound. Overridable per-run via train.py; the values used are
# saved into the checkpoint so export_model.py can rebuild the same shape.
HIDDEN = 256
NUM_LAYERS = 2


def sample_actions(mean, log_std, binary_logits, slot_logits) -> dict:
    """Draw an action from a policy's raw outputs (any leading shape). Plain tensor
    ops rather than `torch.distributions`, because it runs every env step."""
    eps = torch.randn_like(mean)
    raw_cont = mean + log_std.exp() * eps
    slot_log_probs = F.log_softmax(slot_logits, dim=-1)
    # The class with the largest logit plus Gumbel noise is a draw from the softmax.
    gumbel = -torch.empty_like(slot_logits).exponential_().log()
    return {
        "eps": eps,
        "raw_cont": raw_cont,
        "squashed_cont": torch.tanh(raw_cont),
        "binary_action": (torch.rand_like(binary_logits) < torch.sigmoid(binary_logits)).to(mean.dtype),
        "slot_log_probs": slot_log_probs,
        "slot_action": (slot_logits + gumbel).argmax(-1),
    }


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden_size: int = HIDDEN,
        num_layers: int = NUM_LAYERS,
        slot_dim: int = HOTBAR_ACTION_DIM,
        lstm_hidden: int = 0,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.slot_dim = slot_dim
        # `lstm_hidden > 0` adds a memory: an LSTM that reads the trunk's features
        # and carries state across ticks. What it recalls is added to those same
        # features through `memory`, which starts at zero, so a trained MLP given a
        # memory (`add_memory.py`) first plays exactly as before.
        self.lstm_hidden = lstm_hidden
        self.recurrent = lstm_hidden > 0

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_size))
            layers.append(nn.Tanh())
            in_dim = hidden_size
        self.trunk = nn.Sequential(*layers)
        if self.recurrent:
            self.lstm = nn.LSTM(hidden_size, lstm_hidden)
            self.memory = nn.Linear(lstm_hidden, hidden_size)
            nn.init.zeros_(self.memory.weight)
            nn.init.zeros_(self.memory.bias)
        self.continuous_mean = nn.Linear(hidden_size, CONTINUOUS_ACTION_DIM)
        self.continuous_log_std = nn.Parameter(torch.zeros(CONTINUOUS_ACTION_DIM) - 0.5)
        self.binary_logits = nn.Linear(hidden_size, BINARY_ACTION_DIM)
        self.slot_logits = nn.Linear(hidden_size, slot_dim)
        self.value_head = nn.Linear(hidden_size, 1)

    def zero_hidden(self, batch: int, device: torch.device | None = None):
        """A fresh zeroed `(h, c)` LSTM state for `batch` slots, or `None` for
        the non-recurrent MLP."""
        if not self.recurrent:
            return None
        if device is None:
            device = self.continuous_log_std.device
        z = torch.zeros(1, batch, self.lstm_hidden, device=device)
        return (z, z.clone())

    def forward(self, obs: torch.Tensor, hidden=None):
        feat = self.trunk(obs)
        new_hidden = None
        if self.recurrent:
            # `obs` is [N, D] on the rollout hot path (one timestep) and
            # [T, N, D] in the PPO update (a whole sequence); the LSTM wants a
            # leading time axis either way.
            single = feat.dim() == 2
            seq = feat.unsqueeze(0) if single else feat
            recalled, new_hidden = self.lstm(seq, hidden)
            feat = feat + self.memory(recalled.squeeze(0) if single else recalled)
        return (*self._heads(feat), new_hidden)

    def replay(self, obs: torch.Tensor, hidden, done: torch.Tensor):
        """`forward` over a rollout `obs` `[T, N, D]` whose matches may end on the
        way: the state of a slot is zeroed after each step where `done` `[T, N]` is
        set. The LSTM runs over whole stretches between such steps, which is many
        times faster than tick by tick."""
        feat = self.trunk(obs)
        if not self.recurrent:
            return (*self._heads(feat), None)
        last = len(obs) - 1
        recalled, start = [], 0
        for end in [*torch.nonzero(done[:last].any(1)).flatten().tolist(), last]:
            part, (h, c) = self.lstm(feat[start : end + 1], hidden)
            keep = (1.0 - done[end]).view(1, -1, 1)
            hidden = (h * keep, c * keep)
            recalled.append(part)
            start = end + 1
        return (*self._heads(feat + self.memory(torch.cat(recalled))), hidden)

    def _heads(self, feat: torch.Tensor):
        mean = self.continuous_mean(feat)
        # Every continuous action is tanh-squashed, so a std much above 1.0
        # in this raw pre-squash space makes the squashed action a near-
        # uniform +-1 coin flip regardless of the mean; cap log_std at 0.
        log_std = self.continuous_log_std.expand_as(mean).clamp(-3.0, 0.0)
        binary_logits = self.binary_logits(feat)
        slot_logits = self.slot_logits(feat)
        value = self.value_head(feat).squeeze(-1)
        return mean, log_std, binary_logits, slot_logits, value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, hidden=None):
        """Samples an action for rollout collection.

        The log-prob formulas are exactly what
        `Normal` / `Bernoulli(logits=)` / `Categorical(logits=)` compute, so
        `evaluate()` - which still uses the distribution classes - reproduces
        these values (guarded by test_evaluate_matches_act_logprob).
        """
        mean, log_std, binary_logits, slot_logits, value, new_hidden = self.forward(obs, hidden)
        drawn = sample_actions(mean, log_std, binary_logits, slot_logits)

        cont_logprob = (-0.5 * drawn["eps"].pow(2) - log_std - _HALF_LOG_2PI).sum(-1)
        binary_action = drawn["binary_action"]
        binary_logprob = (
            binary_action * F.logsigmoid(binary_logits)
            + (1.0 - binary_action) * F.logsigmoid(-binary_logits)
        ).sum(-1)

        slot_action = drawn["slot_action"]
        slot_logprob = drawn["slot_log_probs"].gather(-1, slot_action.unsqueeze(-1)).squeeze(-1)

        return {
            "squashed_cont": drawn["squashed_cont"],
            "raw_cont": drawn["raw_cont"],
            "binary_action": binary_action,
            "slot_action": slot_action,
            "logprob": cont_logprob + binary_logprob + slot_logprob,
            "value": value,
            "hidden": new_hidden,
        }

    def evaluate(
        self,
        obs: torch.Tensor,
        raw_cont: torch.Tensor,
        binary_action: torch.Tensor,
        slot_action: torch.Tensor,
        hidden=None,
    ):
        """Recomputes log-probs/entropy/value for a PPO update pass. Returns
        `(logprob, entropy, value, new_hidden)` - `new_hidden` is `None` for
        the MLP and the carried LSTM state for the recurrent head."""
        out = self.forward(obs, hidden)
        logprob, entropy = self.score(out, raw_cont, binary_action, slot_action)
        return logprob, entropy, out[4], out[5]

    @staticmethod
    def score(out: tuple, raw_cont: torch.Tensor, binary_action: torch.Tensor, slot_action: torch.Tensor):
        """`(logprob, entropy)` of the given actions under `out`, what `forward` returned."""
        mean, log_std, binary_logits, slot_logits, *_ = out
        std = log_std.exp()

        cont_dist = Normal(mean, std)
        cont_logprob = cont_dist.log_prob(raw_cont).sum(-1)
        cont_entropy = cont_dist.entropy().sum(-1)

        bin_dist = Bernoulli(logits=binary_logits)
        binary_logprob = bin_dist.log_prob(binary_action).sum(-1)
        binary_entropy = bin_dist.entropy().sum(-1)

        slot_dist = Categorical(logits=slot_logits)
        slot_logprob = slot_dist.log_prob(slot_action)
        slot_entropy = slot_dist.entropy()

        logprob = cont_logprob + binary_logprob + slot_logprob
        entropy = cont_entropy + binary_entropy + slot_entropy
        return logprob, entropy


def policy_from_state(state: dict) -> ActorCritic:
    """The policy a state dict was saved from; its shape follows from the weights."""
    model = ActorCritic(
        obs_dim=state["trunk.0.weight"].shape[1],
        hidden_size=state["trunk.0.weight"].shape[0],
        num_layers=sum(k.startswith("trunk.") and k.endswith(".weight") for k in state),
        slot_dim=state["slot_logits.weight"].shape[0],
        lstm_hidden=state["memory.weight"].shape[1] if "memory.weight" in state else 0,
    )
    model.load_state_dict(state)
    return model


class PolicyStack:
    """Several MLP policies of the same shape, played in one batched pass. Each of
    many frozen opponents controls only a few players, and running their small nets
    one after another took half of all training time."""

    def __init__(self, models: list[ActorCritic]) -> None:
        self.models = models
        states = [m.state_dict() for m in models]

        def layer(name: str):
            weight = torch.stack([s[f"{name}.weight"].t() for s in states]).contiguous()  # [M, in, out]
            return weight, torch.stack([s[f"{name}.bias"] for s in states]).unsqueeze(1)  # [M, 1, out]

        self._trunk = [layer(f"trunk.{2 * i}") for i in range(models[0].num_layers)]
        self._mean, self._binary, self._slot = layer("continuous_mean"), layer("binary_logits"), layer("slot_logits")
        self._log_std = torch.stack([s["continuous_log_std"] for s in states]).unsqueeze(1).clamp(-3.0, 0.0)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor):
        """`obs`: `[models, rows, obs_dim]`, each model's own rows. Returns
        `(mean, log_std, binary_logits, slot_logits)` like `ActorCritic.forward`."""
        x = obs
        for weight, bias in self._trunk:
            x = torch.baddbmm(bias, x, weight).tanh_()
        mean = torch.baddbmm(self._mean[1], x, self._mean[0])
        return (mean, self._log_std.expand_as(mean),
                torch.baddbmm(self._binary[1], x, self._binary[0]),
                torch.baddbmm(self._slot[1], x, self._slot[0]))


class RolloutBuffer:
    """Fixed-length rollout storage for `num_slots` parallel agents."""

    def __init__(self, rollout_len: int, num_slots: int, obs_dim: int, device: torch.device,
                 lstm_hidden: int = 0):
        self.rollout_len = rollout_len
        self.num_slots = num_slots
        self.device = device
        # For a recurrent policy: the LSTM state entering this rollout, per
        # slot. Truncated BPTT in `_ppo_update_recurrent` replays the sequence
        # from here; the per-step `done` column resets it at episode edges.
        self.lstm_hidden = lstm_hidden
        if lstm_hidden > 0:
            self.init_h = torch.zeros(1, num_slots, lstm_hidden, device=device)
            self.init_c = torch.zeros(1, num_slots, lstm_hidden, device=device)
        else:
            self.init_h = self.init_c = None

        shape = (rollout_len, num_slots)
        self.obs = torch.zeros(*shape, obs_dim, device=device)
        self.raw_cont = torch.zeros(*shape, CONTINUOUS_ACTION_DIM, device=device)
        self.binary_action = torch.zeros(*shape, BINARY_ACTION_DIM, device=device)
        self.slot_action = torch.zeros(*shape, dtype=torch.long, device=device)
        self.logprob = torch.zeros(*shape, device=device)
        self.reward = torch.zeros(*shape, device=device)
        self.done = torch.zeros(*shape, device=device)
        self.value = torch.zeros(*shape, device=device)
        self.ptr = 0

    def add(self, obs, raw_cont, binary_action, slot_action, logprob, reward, done, value):
        i = self.ptr
        self.obs[i] = obs
        self.raw_cont[i] = raw_cont
        self.binary_action[i] = binary_action
        self.slot_action[i] = torch.as_tensor(slot_action, device=self.device, dtype=torch.long)
        self.logprob[i] = logprob
        self.reward[i] = torch.as_tensor(reward, device=self.device)
        self.done[i] = torch.as_tensor(done, device=self.device, dtype=torch.float32)
        self.value[i] = value
        self.ptr += 1

    def set_init_hidden(self, hidden) -> None:
        """Store the LSTM state the next rollout starts from (`None` = zeros,
        e.g. the very first update). No-op for the MLP."""
        if self.lstm_hidden <= 0:
            return
        if hidden is None:
            self.init_h.zero_()
            self.init_c.zero_()
        else:
            self.init_h.copy_(hidden[0].detach())
            self.init_c.copy_(hidden[1].detach())

    def full(self) -> bool:
        return self.ptr >= self.rollout_len

    def reset(self):
        self.ptr = 0

    def to(self, device: torch.device) -> "RolloutBuffer":
        """Returns a shallow copy with every tensor moved to `device`
        (returns `self` unchanged if already there). Rollout collection runs
        on CPU (a per-step `.cpu().numpy()` would force a GPU sync every env
        step for a network too small to benefit); the whole filled buffer is
        moved here in one bulk transfer before the PPO update.
        """
        if device == self.device:
            return self
        other = RolloutBuffer.__new__(RolloutBuffer)
        other.rollout_len = self.rollout_len
        other.num_slots = self.num_slots
        other.device = device
        other.ptr = self.ptr
        other.lstm_hidden = self.lstm_hidden
        other.init_h = None if self.init_h is None else self.init_h.to(device)
        other.init_c = None if self.init_c is None else self.init_c.to(device)
        for name in (
            "obs",
            "raw_cont",
            "binary_action",
            "slot_action",
            "logprob",
            "reward",
            "done",
            "value",
        ):
            setattr(other, name, getattr(self, name).to(device))
        return other

    def compute_gae(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        advantages = torch.zeros_like(self.reward)
        last_gae = torch.zeros(self.num_slots, device=self.device)
        for t in reversed(range(self.rollout_len)):
            next_value = last_value if t == self.rollout_len - 1 else self.value[t + 1]
            next_nonterminal = 1.0 - self.done[t]
            delta = self.reward[t] + gamma * next_value * next_nonterminal - self.value[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.value
        return advantages, returns


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """The same situations with left and right swapped."""
    index, sign = features.mirror_obs_map()
    frames = obs.shape[-1] // len(index)  # frame stacking repeats the layout
    index = np.concatenate([index + k * len(index) for k in range(frames)])
    return obs[..., torch.as_tensor(index, device=obs.device)] * torch.as_tensor(np.tile(sign, frames), device=obs.device)


def mirror_loss(model: ActorCritic, obs: torch.Tensor, out: tuple | None = None,
                mirrored: tuple | None = None) -> torch.Tensor:
    """How differently the policy acts in a situation and in its mirror image.
    Self-play has no reason to treat left and right alike, so it settles on
    always circling the same way; this removes that habit.

    Situations with the nearest enemy behind are left out: straight behind is its
    own mirror image, where the only symmetric answer is not to turn at all, and a
    policy held to that never turns around.

    `out`: `model(obs)` if the caller already has it (the same in the losses below).
    `mirrored`: `model(mirror_obs(obs))`; a policy with memory needs both, as they
    follow from what it saw before."""
    enemy = features.others_offset()
    in_front = (obs[:, enemy + 4] >= 0).float()  # rel_z, 0 without an enemy
    flip = torch.tensor(features.MIRROR_CONTINUOUS, device=obs.device)
    mean, _, buttons, *_ = out or model(obs)
    m_mean, _, m_buttons, *_ = mirrored or model(mirror_obs(obs))
    moves = (torch.tanh(mean) - torch.tanh(m_mean) * flip).pow(2).sum(-1)
    presses = (torch.sigmoid(buttons) - torch.sigmoid(m_buttons)).pow(2).sum(-1)
    return ((moves + presses) * in_front).mean()


# What `style_loss` compares: move_x and move_z, and every button but attack.
_STYLE_MOVES, _STYLE_BUTTONS = [0, 1], [0, 2, 3, 4]


def style_loss(model: ActorCritic, style: ActorCritic, obs: torch.Tensor, out: tuple | None = None) -> torch.Tensor:
    """How different the policy's footwork (movement keys, jump, sprint, sneak) is
    from that of the frozen policy `style`. Lets a policy that can fight take on
    the way a person moves (see `clone_player.py`).

    Aim and swings are left alone: a copy learned from a few minutes of fights
    knows how rarely the person swings but not when, and a policy held to that
    stops swinging. The loss is bounded, so it can't drown out the reward."""
    mean, _, buttons, *_ = out or model(obs)
    with torch.no_grad():
        s_mean, _, s_buttons, *_ = style(obs)
    moves = torch.tanh(mean[:, _STYLE_MOVES]) - torch.tanh(s_mean[:, _STYLE_MOVES])
    presses = torch.sigmoid(buttons[:, _STYLE_BUTTONS]) - torch.sigmoid(s_buttons[:, _STYLE_BUTTONS])
    return (moves.pow(2).sum(-1) + presses.pow(2).sum(-1)).mean()


# Buttons in the action's order: jump, attack, sprint, use, sneak.
_JUMP, _ATTACK, _SPRINT, _USE = 0, 1, 2, 3
_PITCH = 3  # the continuous action


def keep_effects_loss(teacher: ActorCritic, obs: torch.Tensor, out: tuple) -> torch.Tensor:
    """How differently from the frozen policy `teacher` the policy acts while one of its
    strength, speed and regeneration has run out. Renewing them pays off long after the
    throw, so the reward alone lets a policy forget it (see `teach_potions.py`).

    The slot is compared in all those ticks, looking down, throwing and holding fire only
    while there is a potion to throw or something other than the sword in hand. Everything
    else is left to the reward. Averaged over those ticks, as they are rare; zero once equal."""
    timed = {item: effect for item, effect in features.SPLASH_EFFECTS.items() if effect is not None}
    gone = obs[:, [features.effects_offset() + e for e in timed.values()]] <= 0
    left = obs[:, [features.inventory_offset() + item - 1 for item in timed]] > 0
    missing = gone.any(1)
    busy = missing & ((gone & left).any(1) | (obs[:, features.SELF_SLOT] > 0))

    def over(rows: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
        return (loss * rows).sum() / rows.sum().clamp(min=0.005 * len(obs))

    mean, _, buttons, slots, *_ = out
    with torch.no_grad():
        t_mean, _, t_buttons, t_slots, *_ = teacher(obs)
        chance, wanted = torch.sigmoid(t_buttons[:, [_ATTACK, _USE]]), torch.log_softmax(t_slots, -1)
        unsure = F.binary_cross_entropy_with_logits(t_buttons[:, [_ATTACK, _USE]], chance, reduction="none")
    slot = F.kl_div(torch.log_softmax(slots, -1), wanted, reduction="none", log_target=True).sum(-1)
    press = (F.binary_cross_entropy_with_logits(buttons[:, [_ATTACK, _USE]], chance, reduction="none") - unsure).sum(-1)
    pitch = (torch.tanh(mean[:, _PITCH]) - torch.tanh(t_mean[:, _PITCH])).pow(2)
    return over(missing, slot) + over(busy, press + 4.0 * pitch)


# How often a player that stands still in front of a step should at least try to jump.
_CLIMB_CHANCE = 0.25


def _below_a_step(obs: torch.Tensor) -> torch.Tensor:
    """Which rows hardly move and have a block to climb one block ahead."""
    rise = obs[:, 14] * features.active_constants().terrain_max_amplitude
    return (torch.hypot(obs[:, 1], obs[:, 3]) < 0.03) & (rise > 0.6) & (rise < 1.25)


def explore_loss(model: ActorCritic, obs: torch.Tensor, chance: float, out: tuple | None = None) -> torch.Tensor:
    """Keeps trying to jump, and to let go of sprint, in at least `chance` of the ticks.

    Both are bad in most ticks but decide some: only a jump gets over a block and
    only a hit without sprint is a crit. The many bad ticks push them to a chance of
    zero everywhere before the policy can tell the few good ones apart, and an
    action it never tries it can't learn. Being stuck below a step is so rare that
    `chance` is not enough there: a jump was worth +0.5 and still stayed at 2%, so there
    it is tried at least `_CLIMB_CHANCE` of the time. Zero once the chances are high enough."""
    limit = math.log(chance / (1.0 - chance))
    climb_limit = math.log(_CLIMB_CHANCE / (1.0 - _CLIMB_CHANCE))
    buttons = (out or model(obs))[2]
    jump = buttons[:, _JUMP]
    everywhere = (F.relu(limit - jump).pow(2) + F.relu(limit + buttons[:, _SPRINT]).pow(2)).mean()
    # Averaged over the ticks below a step only: among all of them it would be nothing.
    below = _below_a_step(obs)
    climb = (F.relu(climb_limit - jump).pow(2) * below).sum() / below.sum().clamp(min=1)
    return everywhere + climb


# Far above what the reward pulls at an action with a chance of 1%.
_EXPLORE_COEF = 0.02


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    epochs: int = 4,
    minibatch_size: int = 4096,
    clip_ratio: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    sample_mask: torch.Tensor | None = None,
    mirror_coef: float = 0.0,
    mirror_hidden=None,
    style: ActorCritic | None = None,
    style_coef: float = 0.0,
    explore_chance: float = 0.0,
    effects_teacher: ActorCritic | None = None,
    effects_coef: float = 0.0,
):
    """`mirror_coef`: weight of `mirror_loss`.
    `mirror_hidden`: LSTM policy only, its state at the start of the rollout had it
    seen everything mirrored (`None` = zeros), see `mirrored_state_after`.
    `style`, `style_coef`: the policy to stay close to (without memory) and the
    weight of `style_loss`.
    `explore_chance`: see `explore_loss`, 0 = off.
    `effects_teacher`, `effects_coef`: the policy (without memory) and the weight of
    `keep_effects_loss`.

    `sample_mask`: optional bool `[num_slots]` - when given, only slots
    marked `True` (the learner-controlled ones) contribute to the update.
    Opponent-controlled slots are still collected into the buffer (their
    transitions drive the sim) but must not train the policy toward imitating
    a frozen snapshot or the scripted bot.

    An MLP trains on single ticks in random order. An LSTM policy trains on whole
    slots, replayed from the state they entered the rollout with, so gradients flow
    back through time up to the start of the rollout."""
    T, N = buffer.rollout_len, buffer.num_slots
    device = buffer.obs.device
    keep = torch.ones(N, dtype=torch.bool, device=device) if sample_mask is None else sample_mask.to(device, torch.bool)
    slots = torch.nonzero(keep).squeeze(-1)

    def pick(x: torch.Tensor) -> torch.Tensor:
        """The training slots' part of a `[T, N, ...]` tensor, ticks in a row."""
        return x[:, slots].flatten(0, 1)

    obs = buffer.obs[:, slots] if model.recurrent else pick(buffer.obs)
    raw_cont, binary_action, slot_action = pick(buffer.raw_cont), pick(buffer.binary_action), pick(buffer.slot_action)
    old_logprob, adv, ret = pick(buffer.logprob), pick(advantages), pick(returns)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    if model.recurrent:
        done = buffer.done[:, slots]
        start_state = tuple(x[:, slots] for x in (buffer.init_h, buffer.init_c))
        mirror_start = tuple(x[:, slots] for x in mirror_hidden or model.zero_hidden(N, device))
        ticks = torch.arange(T, device=device).unsqueeze(1) * slots.numel()

        def replay(seq, sl):
            """The policy's output for these slots' rollouts, and for their mirror
            images (`None` if not needed). Both go through the LSTM as one batch: its
            time depends on the number of ticks, hardly on the number of slots."""
            ends, state = done[:, sl], tuple(x[:, sl] for x in start_state)
            if not mirror_coef:
                return tuple(x.flatten(0, 1) for x in model.replay(seq, state, ends)[:5]), None
            state = tuple(torch.cat([x, m[:, sl]], 1) for x, m in zip(state, mirror_start))
            both = model.replay(torch.cat([seq, mirror_obs(seq)], 1), state, torch.cat([ends, ends], 1))[:5]
            return tuple(tuple(x.flatten(0, 1) for x in half) for half in zip(*(x.chunk(2, 1) for x in both)))

    units, per_minibatch = (slots.numel(), max(1, minibatch_size // T)) if model.recurrent else (len(obs), minibatch_size)
    names = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")
    # Summed on the device and pulled to Python floats once at the end -
    # `.item()` forces a host<->device sync.
    sums = torch.zeros(len(names), device=device)
    num_updates = 0

    for _ in range(epochs):
        perm = torch.randperm(units, device=device)
        for start in range(0, units, per_minibatch):
            idx = perm[start : start + per_minibatch]

            # One pass through the network for all the losses below.
            mirrored = None
            if model.recurrent:
                sl, seq = idx, obs[:, idx]
                out, mirrored = replay(seq, sl)
                mb_obs, idx = seq.flatten(0, 1), (ticks + sl).flatten()
            else:
                mb_obs = obs[idx]
                out = model(mb_obs)
            logprob, entropy = model.score(out, raw_cont[idx], binary_action[idx], slot_action[idx])
            value = out[4]
            logratio = logprob - old_logprob[idx]
            ratio = logratio.exp()

            surr1 = ratio * adv[idx]
            surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv[idx]
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = ((value - ret[idx]) ** 2).mean()
            entropy_bonus = entropy.mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus
            if mirror_coef:
                loss = loss + mirror_coef * mirror_loss(model, mb_obs, out, mirrored)
            if style is not None:
                loss = loss + style_coef * style_loss(model, style, mb_obs, out)
            if effects_teacher is not None:
                loss = loss + effects_coef * keep_effects_loss(effects_teacher, mb_obs, out)
            if explore_chance:
                loss = loss + _EXPLORE_COEF * explore_loss(model, mb_obs, explore_chance, out)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                # Schulman's low-variance approx KL(old||new); clip fraction
                # is the share of samples the PPO ratio clamp actually bit.
                approx_kl = ((ratio - 1.0) - logratio).mean()
                clip_frac = ((ratio - 1.0).abs() > clip_ratio).float().mean()
                sums += torch.stack([policy_loss, value_loss, entropy_bonus, approx_kl, clip_frac])
            num_updates += 1

    return dict(zip(names, (sums / max(num_updates, 1)).tolist()))


@torch.no_grad()
def mirrored_state_after(model: ActorCritic, buffer: RolloutBuffer, hidden):
    """The LSTM state at the end of the rollout in `buffer`, had the policy seen it
    mirrored, starting from `hidden` (`None` = zeros). The next rollout's mirror
    loss starts there: against an empty memory it would punish remembering."""
    hidden = hidden or model.zero_hidden(buffer.num_slots, buffer.obs.device)
    return model.replay(mirror_obs(buffer.obs), hidden, buffer.done)[5]
