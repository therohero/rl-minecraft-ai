"""Convert a checkpoint from observation version 10, 11 or 12 to the current one.

Version 11 added one input, `self_sprint_ready`; version 12 added `hurt` for every
other player; version 13 added the items, inputs and actions of all MCTiers kits.
The converted policy ignores the new inputs, never picks a new action on its own and
plays exactly as before, until training gives them a meaning.

    python training/python/upgrade_checkpoint.py old.pt new.pt
"""

import argparse

import torch

import features

OLD_VERSIONS = (10, 11, 12)
OLD_SLOT_DIM = 26  # 9 slots + 17 items; the new items' actions come after
REMOVED_COMBAT_KEYS = ("lava_damage_rate",)  # the sim refuses settings it doesn't know
NEVER = -30.0  # logit of an action the old policy didn't have


def _columns(version: int, constants: dict) -> list[str]:
    """A name for every policy input of `version`, in order."""
    new = version >= 13
    names = [f"self{k}" for k in range(29)]
    names += ["sprint_ready"] if version >= 11 else []
    names += [f"self_v13_{k}" for k in range(9)] if new else []
    names += [f"effect{k}" for k in range(10 if new else 9)]
    names += [f"item{k}" for k in range(1, 34 if new else 17)]
    names += [f"hotbar{k}" for k in range(9)]
    names += [f"held{k}" for k in range(34)] if new else []
    other = 19 if new else 14 if version == 12 else 13
    for i in range(constants["max_observed_enemies"] + constants["max_observed_teammates"]):
        names += [f"other{i}_{k}" for k in range(other)]
    for i in range(constants["max_observed_projectiles"]):
        names += [f"projectile{i}_{k}" for k in range(8 if new else 7)]
    crystals = constants.get("max_observed_crystals", 0) if new else 0
    names += [f"crystal{k}" for k in range(4 * crystals)]
    for i in range(constants["block_view_size"] ** 2):
        names += [f"column{i}_{k}" for k in range(6 if crystals else 4)]
    return names + [f"global{k}" for k in range(3)]


def upgrade(ckpt: dict) -> dict:
    version = ckpt.get("wire_version", 9)
    if version not in OLD_VERSIONS:
        raise ValueError(f"expected observation version 10, 11 or 12, got {version}")
    if ckpt.get("frame_stack", 1) != 1 or ckpt.get("arch", {}).get("lstm_hidden", 0):
        raise ValueError("only frame_stack=1 MLP checkpoints can be converted")
    weights = dict(ckpt["model_state_dict"])
    constants = {**features.active_constants().__dict__, **(ckpt.get("sim_constants") or {})}

    old_w = weights["trunk.0.weight"]
    old, new = _columns(version, constants), _columns(features.WIRE_VERSION, constants)
    if len(old) != old_w.shape[1]:
        raise ValueError(f"the policy takes {old_w.shape[1]} inputs, version {version} has {len(old)}")
    place = {name: k for k, name in enumerate(new)}
    w = old_w.new_zeros(len(old_w), len(new))
    w[:, [place[name] for name in old]] = old_w
    weights["trunk.0.weight"] = w

    added = features.HOTBAR_ACTION_DIM - OLD_SLOT_DIM
    slot_w, slot_b = weights["slot_logits.weight"], weights["slot_logits.bias"]
    weights["slot_logits.weight"] = torch.cat([slot_w, slot_w.new_zeros(added, slot_w.shape[1])])
    weights["slot_logits.bias"] = torch.cat([slot_b, slot_b.new_full((added,), NEVER)])

    out = {**ckpt, "model_state_dict": weights, "wire_version": features.WIRE_VERSION, "obs_dim": len(new)}
    out["arch"] = {**(ckpt.get("arch") or {}), "slot_dim": features.HOTBAR_ACTION_DIM}
    if sim_config := ckpt.get("sim_config"):
        combat = {k: v for k, v in (sim_config.get("combat") or {}).items() if k not in REMOVED_COMBAT_KEYS}
        out["sim_config"] = {**sim_config, "combat": combat}
    out.pop("optimizer_state_dict", None)  # Adam's moments have the old shape
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    args = ap.parse_args()
    torch.save(upgrade(torch.load(args.old, map_location="cpu", weights_only=False)), args.new)
