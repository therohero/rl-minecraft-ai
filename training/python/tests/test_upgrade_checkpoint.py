"""upgrade_checkpoint.py: a converted policy plays exactly as before."""

import numpy as np
import pytest
import torch

import features
from ppo_agent import ActorCritic
from upgrade_checkpoint import NEW_INPUT, upgrade


def test_the_converted_policy_ignores_the_new_input():
    old = ActorCritic(features.OBS_DIM - 1)
    ckpt = {"model_state_dict": old.state_dict(), "wire_version": 10, "obs_dim": features.OBS_DIM - 1,
            "optimizer_state_dict": {}}
    new = ActorCritic(features.OBS_DIM)
    out = upgrade(ckpt)
    new.load_state_dict(out["model_state_dict"])
    features.require_current_obs(out, "converted")
    assert "optimizer_state_dict" not in out

    x = torch.randn(8, features.OBS_DIM)
    before = torch.cat([x[:, :NEW_INPUT], x[:, NEW_INPUT + 1:]], dim=1)
    for a, b in zip(old(before), new(x)):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="expected observation version 10"):
        upgrade(out)


def test_the_new_input_is_where_the_features_put_it():
    raw = np.zeros((1, features.WIRE_FLOATS_PER_SLOT), dtype=np.float32)
    raw[0, features.OBS_SELF_SCALARS - 1] = 1.0
    assert features.wire_batch_to_obs(raw)[0, NEW_INPUT] == 1.0
