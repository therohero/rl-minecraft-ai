"""Pieces of rollout.py that need no simulation."""

import numpy as np
import torch

from ppo_agent import ActorCritic
from rollout import act_for


def test_only_the_live_slots_are_computed_and_they_keep_their_places():
    model = ActorCritic(obs_dim=12, hidden_size=16, num_layers=1)
    obs, live = torch.randn(5, 12), np.array([True, False, True, True, False])
    out = act_for(model, obs, None, live)
    value = model.forward(obs)[4]
    torch.testing.assert_close(out["value"][live], value[live])
    assert not out["value"][~live].any()
    logprob, *_ = model.evaluate(obs, out["raw_cont"], out["binary_action"], out["slot_action"])
    torch.testing.assert_close(out["logprob"][live], logprob[live])
    assert out["slot_action"].dtype == torch.int64 and out["hidden"] is None


def test_the_live_slots_of_a_policy_with_a_memory_keep_their_state():
    model = ActorCritic(obs_dim=12, hidden_size=16, num_layers=1, lstm_hidden=6)
    obs, live = torch.randn(5, 12), np.array([True, False, True, True, False])
    before = tuple(torch.randn(1, 5, 6) for _ in range(2))
    out = act_for(model, obs, before, live)
    after = model(obs, before)[5]
    for got, want in zip(out["hidden"], after):
        torch.testing.assert_close(got[:, live], want[:, live])
        assert not got[:, ~live].any()
