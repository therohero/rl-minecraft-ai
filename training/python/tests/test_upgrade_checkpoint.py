"""upgrade_checkpoint.py: a converted policy plays exactly as before."""

import numpy as np
import pytest
import torch

import features
from ppo_agent import ActorCritic
from upgrade_checkpoint import NEVER, OLD_SLOT_DIM, upgrade


def new_columns(version: int) -> list[int]:
    """The policy inputs that observation `version` didn't have yet, found through
    the wire row so they are where the features really put them."""
    marked = list(range(28, features.OBS_SELF_SCALARS))  # what version 13 knows about yourself
    if version == 10:
        marked.append(27)  # self_sprint_ready
    marked.append(features.OBS_SELF_FLOATS - 1)  # the last effect
    inventory = features.OBS_SELF_FLOATS
    marked += range(inventory + 16, inventory + features.OBS_INVENTORY_FLOATS)
    w = inventory + features.OBS_INVENTORY_FLOATS + features.OBS_HOTBAR_FLOATS
    c = features.active_constants()
    known = 14 if version == 12 else 13
    for _ in range(c.max_observed_enemies + c.max_observed_teammates):
        marked += range(w + known, w + features.OBS_OTHER_FLOATS)
        w += features.OBS_OTHER_FLOATS
    for _ in range(c.max_observed_projectiles):
        w += features.OBS_PROJ_FLOATS
        marked.append(w - 1)  # its kind
    raw = np.zeros((2, features.WIRE_FLOATS_PER_SLOT), dtype=np.float32)
    raw[1, marked] = 1.0
    empty, row = features.wire_batch_to_obs(raw)
    columns = np.nonzero(row != empty)[0].tolist()
    assert len(columns) == len(marked)
    # The held item one-hot, which the wire has only as an id.
    held = features.others_offset() - features.ITEM_COUNT
    return sorted(columns + list(range(held, held + features.ITEM_COUNT)))


@pytest.mark.parametrize("version", [10, 11, 12])
def test_the_converted_policy_ignores_the_new_inputs(version):
    added = new_columns(version)
    kept = [i for i in range(features.OBS_DIM) if i not in added]
    old = ActorCritic(len(kept), slot_dim=OLD_SLOT_DIM)
    ckpt = {"model_state_dict": old.state_dict(), "wire_version": version, "obs_dim": len(kept),
            "arch": {"slot_dim": OLD_SLOT_DIM}, "optimizer_state_dict": {},
            "sim_config": {"kit": "sword", "combat": {"lava_damage_rate": 4.0, "arrow_drag": 0.99}}}
    new = ActorCritic(features.OBS_DIM)
    out = upgrade(ckpt)
    new.load_state_dict(out["model_state_dict"])
    features.require_current_obs(out, "converted")
    assert "optimizer_state_dict" not in out and out["obs_dim"] == features.OBS_DIM
    assert out["sim_config"] == {"kit": "sword", "combat": {"arrow_drag": 0.99}}
    assert out["arch"]["slot_dim"] == features.HOTBAR_ACTION_DIM

    x = torch.randn(8, features.OBS_DIM)
    mean, std, binary, slot, value, _ = new(x)
    old_mean, old_std, old_binary, old_slot, old_value, _ = old(x[:, kept])
    for a, b in [(old_mean, mean), (old_std, std), (old_binary, binary), (old_value, value),
                 (old_slot, slot[:, :OLD_SLOT_DIM])]:
        torch.testing.assert_close(a, b)
    assert (slot[:, OLD_SLOT_DIM:] == NEVER).all()
    with pytest.raises(ValueError, match="expected observation version"):
        upgrade(out)


def test_version_12_had_251_inputs():
    assert features.OBS_DIM - len(new_columns(12)) == 251
