"""upgrade_checkpoint.py: a converted policy plays exactly as before."""

import numpy as np
import pytest
import torch

import features
from ppo_agent import ActorCritic
from upgrade_checkpoint import upgrade


def new_columns(version: int) -> list[int]:
    """The policy inputs that observation `version` didn't have yet, found through
    the wire row so they are where the features really put them."""
    marked = []
    if version == 10:
        marked.append(features.OBS_SELF_SCALARS - 1)  # self_sprint_ready
    first = features.OBS_SELF_FLOATS + features.OBS_INVENTORY_FLOATS + features.OBS_HOTBAR_FLOATS
    c = features.active_constants()
    for k in range(c.max_observed_enemies + c.max_observed_teammates):
        marked.append(first + features.OBS_OTHER_FLOATS * (k + 1) - 1)  # hurt
    raw = np.zeros((2, features.WIRE_FLOATS_PER_SLOT), dtype=np.float32)
    raw[1, marked] = 1.0
    empty, row = features.wire_batch_to_obs(raw)
    columns = np.nonzero(row != empty)[0].tolist()
    assert len(columns) == len(marked)
    return columns


@pytest.mark.parametrize("version", [10, 11])
def test_the_converted_policy_ignores_the_new_inputs(version):
    kept = [i for i in range(features.OBS_DIM) if i not in new_columns(version)]
    old = ActorCritic(len(kept))
    ckpt = {"model_state_dict": old.state_dict(), "wire_version": version, "obs_dim": len(kept),
            "optimizer_state_dict": {}}
    new = ActorCritic(features.OBS_DIM)
    out = upgrade(ckpt)
    new.load_state_dict(out["model_state_dict"])
    features.require_current_obs(out, "converted")
    assert "optimizer_state_dict" not in out and out["obs_dim"] == features.OBS_DIM

    x = torch.randn(8, features.OBS_DIM)
    for a, b in zip(old(x[:, kept]), new(x)):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="expected observation version 10 or 11"):
        upgrade(out)
