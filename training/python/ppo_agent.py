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
        # `lstm_hidden > 0` swaps the memoryless MLP for a recurrent head: a
        # single-layer LSTM after the trunk carries state across ticks, so the
        # policy has unbounded (truncated-BPTT) memory for the POMDP instead of
        # the fixed window `--frame-stack` gives. The MLP stays the default.
        self.lstm_hidden = lstm_hidden
        self.recurrent = lstm_hidden > 0

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_size))
            layers.append(nn.Tanh())
            in_dim = hidden_size
        self.trunk = nn.Sequential(*layers)
        head_dim = hidden_size
        if self.recurrent:
            self.lstm = nn.LSTM(hidden_size, lstm_hidden)
            head_dim = lstm_hidden
        self.continuous_mean = nn.Linear(head_dim, CONTINUOUS_ACTION_DIM)
        self.continuous_log_std = nn.Parameter(torch.zeros(CONTINUOUS_ACTION_DIM) - 0.5)
        self.binary_logits = nn.Linear(head_dim, BINARY_ACTION_DIM)
        self.slot_logits = nn.Linear(head_dim, slot_dim)
        self.value_head = nn.Linear(head_dim, 1)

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
            seq, new_hidden = self.lstm(seq, hidden)
            feat = seq.squeeze(0) if single else seq
        mean = self.continuous_mean(feat)
        # Every continuous action is tanh-squashed, so a std much above 1.0
        # in this raw pre-squash space makes the squashed action a near-
        # uniform +-1 coin flip regardless of the mean; cap log_std at 0.
        log_std = self.continuous_log_std.expand_as(mean).clamp(-3.0, 0.0)
        binary_logits = self.binary_logits(feat)
        slot_logits = self.slot_logits(feat)
        value = self.value_head(feat).squeeze(-1)
        return mean, log_std, binary_logits, slot_logits, value, new_hidden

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


def mirror_loss(model: ActorCritic, obs: torch.Tensor, out: tuple | None = None) -> torch.Tensor:
    """How differently the policy acts in a situation and in its mirror image.
    Self-play has no reason to treat left and right alike, so it settles on
    always circling the same way; this removes that habit.

    Situations with the nearest enemy behind are left out: straight behind is its
    own mirror image, where the only symmetric answer is not to turn at all, and a
    policy held to that never turns around.

    `out`: `model(obs)` if the caller already has it (the same in the losses below)."""
    enemy = features.others_offset()
    in_front = (obs[:, enemy + 4] >= 0).float()  # rel_z, 0 without an enemy
    index, sign = features.mirror_obs_map()
    frames = obs.shape[-1] // len(index)  # frame stacking repeats the layout
    index = np.concatenate([index + k * len(index) for k in range(frames)])
    index = torch.as_tensor(index, device=obs.device)
    sign = torch.as_tensor(np.tile(sign, frames), device=obs.device)
    flip = torch.tensor(features.MIRROR_CONTINUOUS, device=obs.device)
    mean, _, buttons, *_ = out or model(obs)
    m_mean, _, m_buttons, *_ = model(obs[:, index] * sign)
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
_JUMP, _SPRINT = 0, 2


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
    style: ActorCritic | None = None,
    style_coef: float = 0.0,
    explore_chance: float = 0.0,
):
    """`mirror_coef`: weight of `mirror_loss` (MLP policy only).
    `style`, `style_coef`: the policy to stay close to and the weight of
    `style_loss` (MLP policy only).
    `explore_chance`: see `explore_loss`, 0 = off (MLP policy only).

    `sample_mask`: optional bool `[num_slots]` - when given, only slots
    marked `True` (the learner-controlled ones) contribute to the update.
    Opponent-controlled slots are still collected into the buffer (their
    transitions drive the sim) but must not train the policy toward imitating
    a frozen snapshot or the scripted bot."""
    if getattr(buffer, "lstm_hidden", 0) > 0:
        if mirror_coef or explore_chance or style is not None:
            raise ValueError("mirror_coef, explore_chance and style are not supported with an LSTM policy")
        return _ppo_update_recurrent(
            model, optimizer, buffer, advantages, returns,
            epochs=epochs, minibatch_size=minibatch_size, clip_ratio=clip_ratio,
            value_coef=value_coef, entropy_coef=entropy_coef,
            max_grad_norm=max_grad_norm, sample_mask=sample_mask,
        )
    T, N = buffer.rollout_len, buffer.num_slots
    obs = buffer.obs.reshape(T * N, -1)
    raw_cont = buffer.raw_cont.reshape(T * N, -1)
    binary_action = buffer.binary_action.reshape(T * N, -1)
    slot_action = buffer.slot_action.reshape(T * N)
    old_logprob = buffer.logprob.reshape(T * N)
    adv = advantages.reshape(T * N)
    ret = returns.reshape(T * N)

    if sample_mask is not None:
        # buffer tensors are [T, N, ...] flattened row-major, so slot n lives
        # at indices n, N+n, 2N+n, ... -> tiling the [N] mask T times lines up.
        keep = sample_mask.to(device=obs.device, dtype=torch.bool).repeat(T)
        obs, raw_cont, binary_action = obs[keep], raw_cont[keep], binary_action[keep]
        slot_action, old_logprob = slot_action[keep], old_logprob[keep]
        adv, ret = adv[keep], ret[keep]

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    total_size = obs.shape[0]
    # Accumulated as device tensors and pulled to Python floats once at the
    # end - `.item()` forces a host<->device sync.
    policy_loss_sum = torch.zeros((), device=obs.device)
    value_loss_sum = torch.zeros((), device=obs.device)
    entropy_sum = torch.zeros((), device=obs.device)
    approx_kl_sum = torch.zeros((), device=obs.device)
    clip_frac_sum = torch.zeros((), device=obs.device)
    num_updates = 0

    for _ in range(epochs):
        perm = torch.randperm(total_size, device=obs.device)
        for start in range(0, total_size, minibatch_size):
            idx = perm[start : start + minibatch_size]

            # One pass through the network for all the losses below.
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
                loss = loss + mirror_coef * mirror_loss(model, mb_obs, out)
            if style is not None:
                loss = loss + style_coef * style_loss(model, style, mb_obs, out)
            if explore_chance:
                loss = loss + _EXPLORE_COEF * explore_loss(model, mb_obs, explore_chance, out)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                # Schulman's low-variance approx KL(old||new); clip fraction
                # is the share of samples the PPO ratio clamp actually bit.
                approx_kl_sum += ((ratio - 1.0) - logratio).mean()
                clip_frac_sum += ((ratio - 1.0).abs() > clip_ratio).float().mean()

            policy_loss_sum += policy_loss.detach()
            value_loss_sum += value_loss.detach()
            entropy_sum += entropy_bonus.detach()
            num_updates += 1

    denom = max(num_updates, 1)
    return {
        "policy_loss": (policy_loss_sum / denom).item(),
        "value_loss": (value_loss_sum / denom).item(),
        "entropy": (entropy_sum / denom).item(),
        "approx_kl": (approx_kl_sum / denom).item(),
        "clip_frac": (clip_frac_sum / denom).item(),
    }


def _ppo_update_recurrent(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    epochs: int,
    minibatch_size: int,
    clip_ratio: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float,
    sample_mask: torch.Tensor | None,
):
    """PPO update for the LSTM head. The minibatch unit is a whole slot
    sequence, not a flattened transition: the rollout is replayed step by step
    from `buffer.init_h/init_c` so gradients flow back through time (truncated
    at the rollout boundary), with the hidden state zeroed for any slot whose
    previous step ended its episode. `sample_mask` drops opponent slots from
    both the loss and the advantage normalization, exactly as the MLP path.
    """
    T, N = buffer.rollout_len, buffer.num_slots
    device = buffer.obs.device
    obs = buffer.obs                    # [T, N, D]
    raw_cont = buffer.raw_cont          # [T, N, 4]
    binary_action = buffer.binary_action
    slot_action = buffer.slot_action    # [T, N]
    old_logprob = buffer.logprob        # [T, N]
    done = buffer.done                  # [T, N]

    if sample_mask is not None:
        slot_keep = sample_mask.to(device=device, dtype=torch.bool)
    else:
        slot_keep = torch.ones(N, dtype=torch.bool, device=device)
    train_slots = torch.nonzero(slot_keep, as_tuple=False).squeeze(-1)

    adv_keep = advantages[:, slot_keep]
    adv = (advantages - adv_keep.mean()) / (adv_keep.std() + 1e-8)
    ret = returns

    seq_per_mb = max(1, minibatch_size // T)

    policy_loss_sum = torch.zeros((), device=device)
    value_loss_sum = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    approx_kl_sum = torch.zeros((), device=device)
    clip_frac_sum = torch.zeros((), device=device)
    num_updates = 0

    for _ in range(epochs):
        perm = train_slots[torch.randperm(train_slots.numel(), device=device)]
        for start in range(0, perm.numel(), seq_per_mb):
            sl = perm[start : start + seq_per_mb]
            h = buffer.init_h[:, sl].contiguous()
            c = buffer.init_c[:, sl].contiguous()

            lp_steps, ent_steps, val_steps = [], [], []
            for t in range(T):
                if t > 0:
                    keep = (1.0 - done[t - 1, sl]).view(1, -1, 1)
                    h = h * keep
                    c = c * keep
                lp, ent, val, (h, c) = model.evaluate(
                    obs[t, sl], raw_cont[t, sl], binary_action[t, sl], slot_action[t, sl], (h, c)
                )
                lp_steps.append(lp)
                ent_steps.append(ent)
                val_steps.append(val)

            logprob = torch.stack(lp_steps)        # [T, b]
            entropy = torch.stack(ent_steps)
            value = torch.stack(val_steps)
            mb_adv = adv[:, sl]
            mb_ret = ret[:, sl]

            logratio = logprob - old_logprob[:, sl]
            ratio = logratio.exp()
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((value - mb_ret) ** 2).mean()
            entropy_bonus = entropy.mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl_sum += ((ratio - 1.0) - logratio).mean()
                clip_frac_sum += ((ratio - 1.0).abs() > clip_ratio).float().mean()
            policy_loss_sum += policy_loss.detach()
            value_loss_sum += value_loss.detach()
            entropy_sum += entropy_bonus.detach()
            num_updates += 1

    denom = max(num_updates, 1)
    return {
        "policy_loss": (policy_loss_sum / denom).item(),
        "value_loss": (value_loss_sum / denom).item(),
        "entropy": (entropy_sum / denom).item(),
        "approx_kl": (approx_kl_sum / denom).item(),
        "clip_frac": (clip_frac_sum / denom).item(),
    }
