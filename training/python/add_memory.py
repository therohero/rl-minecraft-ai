"""Give a trained policy without a memory (an MLP) an LSTM, so training can go on
with `--lstm` instead of starting from scratch.

The LSTM reads the policy's own features and adds what it recalls to them through
a layer that starts at zero. The converted policy plays exactly as before, until
training finds a use for the memory.

    python training/python/add_memory.py old.pt new.pt --lstm-hidden 128
"""

import argparse

import torch

import features
from ppo_agent import ActorCritic, policy_from_state


def add_memory(ckpt: dict, lstm_hidden: int) -> dict:
    features.require_current_obs(ckpt, "checkpoint")
    if ckpt.get("frame_stack", 1) != 1:
        raise ValueError("a policy with --frame-stack and an LSTM can't be exported")
    old = policy_from_state(ckpt["model_state_dict"])
    if old.recurrent:
        raise ValueError("this policy already has a memory")
    new = ActorCritic(old.trunk[0].in_features, old.hidden_size, old.num_layers, old.slot_dim, lstm_hidden)
    new.load_state_dict({**new.state_dict(), **ckpt["model_state_dict"]})

    out = {**ckpt, "model_state_dict": new.state_dict()}
    out["arch"] = {**(ckpt.get("arch") or {}), "lstm_hidden": lstm_hidden}
    if adam := ckpt.get("optimizer_state_dict"):
        # Adam numbers the weights in order, and the new ones sit in between. They
        # have no momentum yet; the others keep theirs, so training goes on smoothly.
        place = {name: k for k, (name, _) in enumerate(new.named_parameters())}
        moved = {place[name]: adam["state"][k] for k, (name, _) in enumerate(old.named_parameters()) if k in adam["state"]}
        groups = [{**adam["param_groups"][0], "params": list(range(len(place)))}]
        out["optimizer_state_dict"] = {"state": moved, "param_groups": groups}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--lstm-hidden", type=int, default=256, help="size of the memory (default 256, as train.py's)")
    args = ap.parse_args()
    torch.save(add_memory(torch.load(args.old, map_location="cpu", weights_only=False), args.lstm_hidden), args.new)
