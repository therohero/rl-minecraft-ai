"""Convert a checkpoint from observation version 10 or 11 to the current one.

Version 11 added one input, `self_sprint_ready`; version 12 added `hurt` for every
other player. The converted policy ignores the new inputs and plays exactly as
before, until training gives them a meaning.

    python training/python/upgrade_checkpoint.py old.pt new.pt
"""

import argparse

import torch

import features

SPRINT_READY = 29  # column of self_sprint_ready in the policy input
OTHERS_V11 = (
    features.OBS_SELF_FLOATS + 2 + features.OBS_INVENTORY_FLOATS + features.OBS_HOTBAR_FLOATS
)  # where the other players' blocks start
OTHER_FLOATS_V11 = 13


def _insert_zeros(w: torch.Tensor, column: int) -> torch.Tensor:
    return torch.cat([w[:, :column], w.new_zeros(len(w), 1), w[:, column:]], dim=1)


def upgrade(ckpt: dict) -> dict:
    version = ckpt.get("wire_version", 9)
    if version not in (10, 11):
        raise ValueError(f"expected observation version 10 or 11, got {version}")
    if ckpt.get("frame_stack", 1) != 1 or ckpt.get("arch", {}).get("lstm_hidden", 0):
        raise ValueError("only frame_stack=1 MLP checkpoints can be converted")
    weights = dict(ckpt["model_state_dict"])
    w = weights["trunk.0.weight"]
    if version == 10:
        w = _insert_zeros(w, SPRINT_READY)
    constants = {**features.active_constants().__dict__, **(ckpt.get("sim_constants") or {})}
    others = constants["max_observed_enemies"] + constants["max_observed_teammates"]
    for k in reversed(range(others)):  # last first, so the columns before it stay put
        w = _insert_zeros(w, OTHERS_V11 + OTHER_FLOATS_V11 * (k + 1))
    weights["trunk.0.weight"] = w
    out = {**ckpt, "model_state_dict": weights, "wire_version": features.WIRE_VERSION, "obs_dim": w.shape[1]}
    out.pop("optimizer_state_dict", None)  # Adam's moments have the old shape
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    args = ap.parse_args()
    torch.save(upgrade(torch.load(args.old, map_location="cpu", weights_only=False)), args.new)
