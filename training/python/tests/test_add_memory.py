"""A policy that was given a memory plays as before and can learn to use it."""

import pytest
import torch

import features
from add_memory import add_memory
from ppo_agent import ActorCritic, policy_from_state


def _trained_checkpoint():
    torch.manual_seed(0)
    model = ActorCritic(hidden_size=16, num_layers=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        sum(x.pow(2).mean() for x in model(torch.randn(8, features.OBS_DIM))[:5]).backward()
        opt.step()
    return model, {"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "update": 7,
                   "wire_version": features.WIRE_VERSION, "arch": {"hidden_size": 16, "num_layers": 2, "lstm_hidden": 0}}


def test_the_converted_policy_plays_the_same_on_every_tick():
    old, ckpt = _trained_checkpoint()
    new = policy_from_state(add_memory(ckpt, 12)["model_state_dict"])
    hidden = new.zero_hidden(6)
    for _ in range(5):
        obs = torch.randn(6, features.OBS_DIM)
        *got, hidden = new(obs, hidden)
        assert all(torch.equal(a, b) for a, b in zip(got, old(obs)))
    assert hidden[0].abs().sum() > 0, "the memory already fills up"


def test_adam_keeps_the_momentum_of_the_old_weights():
    old, ckpt = _trained_checkpoint()
    out = add_memory(ckpt, 12)
    assert out["update"] == 7 and out["arch"]["lstm_hidden"] == 12
    new = policy_from_state(out["model_state_dict"])
    opt = torch.optim.Adam(new.parameters(), lr=1e-3)
    opt.load_state_dict(out["optimizer_state_dict"])
    before = dict(zip((n for n, _ in old.named_parameters()), ckpt["optimizer_state_dict"]["state"].values()))
    for name, p in new.named_parameters():
        if name in before:
            torch.testing.assert_close(opt.state[p]["exp_avg"], before[name]["exp_avg"])
        else:
            assert name.startswith(("lstm.", "memory.")) and p not in opt.state
    new(torch.randn(4, features.OBS_DIM), new.zero_hidden(4))[4].sum().backward()
    opt.step()
    assert new.memory.weight.abs().sum() > 0, "the memory can be learned from the first step"


def test_a_policy_with_a_memory_is_refused():
    _, ckpt = _trained_checkpoint()
    with pytest.raises(ValueError, match="already"):
        add_memory(add_memory(ckpt, 4), 4)
