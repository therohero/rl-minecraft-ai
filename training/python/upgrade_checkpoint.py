"""Convert a checkpoint from observation version 10 to 11.

Version 11 added one input, `self_sprint_ready`. The converted policy ignores it
and plays exactly as before, until training gives it a meaning.

    python training/python/upgrade_checkpoint.py old.pt new.pt
"""

import argparse

import torch

import features

NEW_INPUT = 29  # column of self_sprint_ready in the policy input


def upgrade(ckpt: dict) -> dict:
    if ckpt.get("wire_version", 9) != 10:
        raise ValueError(f"expected observation version 10, got {ckpt.get('wire_version', 9)}")
    if ckpt.get("frame_stack", 1) != 1 or ckpt.get("arch", {}).get("lstm_hidden", 0):
        raise ValueError("only frame_stack=1 MLP checkpoints can be converted")
    weights = dict(ckpt["model_state_dict"])
    w = weights["trunk.0.weight"]
    weights["trunk.0.weight"] = torch.cat([w[:, :NEW_INPUT], w.new_zeros(len(w), 1), w[:, NEW_INPUT:]], dim=1)
    out = {**ckpt, "model_state_dict": weights, "wire_version": features.WIRE_VERSION, "obs_dim": ckpt["obs_dim"] + 1}
    out.pop("optimizer_state_dict", None)  # Adam's moments have the old shape
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    args = ap.parse_args()
    torch.save(upgrade(torch.load(args.old, map_location="cpu", weights_only=False)), args.new)
