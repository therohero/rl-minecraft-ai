"""The checkpoints of a training run: saving, resuming, pruning and wiping them."""

import glob
import os
import re

import torch

import features
from env import SelfPlayArenaEnv
from logging_setup import get_logger
from ppo_agent import ActorCritic, policy_from_state

log = get_logger(__name__)


def latest_checkpoint(checkpoint_dir: str) -> str:
    """Where the auto-resume point of a run is, whether it exists or not."""
    return os.path.join(checkpoint_dir, "latest.pt")


def numbered_checkpoints(checkpoint_dir: str) -> list[tuple[int, str]]:
    """`(update, path)` for every `policy_update_<n>.pt` in the dir, sorted
    ascending by update number (unparseable names are skipped)."""
    out = []
    for path in glob.glob(os.path.join(checkpoint_dir, "policy_update_*.pt")):
        m = re.search(r"policy_update_(\d+)\.pt$", os.path.basename(path))
        if m:
            out.append((int(m.group(1)), path))
    return sorted(out)


def wipe_checkpoints(checkpoint_dir: str) -> int:
    """Deletes `latest.pt` and every numbered snapshot in `checkpoint_dir`.
    Returns the number of files removed. Used by `--fresh`."""
    removed = 0
    paths = [p for _, p in numbered_checkpoints(checkpoint_dir)]
    latest = latest_checkpoint(checkpoint_dir)
    if os.path.isfile(latest):
        paths.append(latest)
    # The opponent-league snapshots are part of the run state too.
    paths += glob.glob(os.path.join(checkpoint_dir, "league", "snapshot_*.pt"))
    for path in paths:
        try:
            os.remove(path)
            removed += 1
        except OSError as e:
            log.warning("could not delete %s: %s", path, e)
    return removed


def save_checkpoint(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    update: int,
    checkpoint_dir: str,
    env: SelfPlayArenaEnv | None = None,
    keep_checkpoints: int = 3,
) -> None:
    """Writes `latest.pt` (the auto-resume point) and the numbered
    `policy_update_<update>.pt` history file, then prunes old snapshots.
    Called every `--checkpoint-every` updates and once more on any exit."""
    # The policy's real input width (== base feature width x --frame-stack).
    policy_obs_dim = model.trunk[0].in_features
    frame_stack = max(1, round(policy_obs_dim / features.OBS_DIM))
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "update": update,
        "obs_dim": policy_obs_dim,
        "wire_version": features.WIRE_VERSION,
        "frame_stack": frame_stack,
        # Enough to rebuild the exact policy for export/inference without
        # re-deriving anything: trunk shape, and the sim-side normalization
        # constants this run trained against.
        "arch": {
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "slot_dim": model.slot_dim,
            "lstm_hidden": model.lstm_hidden,
        },
        "sim_constants": features.active_constants().__dict__,
        "sim_config": getattr(env, "sim_config", None),
    }
    ckpt_path = os.path.join(checkpoint_dir, f"policy_update_{update}.pt")
    latest_path = latest_checkpoint(checkpoint_dir)
    torch.save(payload, ckpt_path)
    # Write `latest.pt` via a temp file + rename so it's never a half-written
    # file if the process dies mid-save (rename is atomic on the same fs).
    tmp_path = latest_path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, latest_path)
    log.info("saved checkpoint: %s", ckpt_path)

    # Prune the oldest numbered snapshots so a long run doesn't slowly fill
    # the disk. `latest.pt` is separate and always kept.
    if keep_checkpoints > 0:
        snapshots = numbered_checkpoints(checkpoint_dir)
        for _, old_path in snapshots[:-keep_checkpoints]:
            try:
                os.remove(old_path)
                log.info("pruned old checkpoint: %s", old_path)
            except OSError as e:
                log.warning("could not prune %s: %s", old_path, e)


def _require_same_shape(ckpt: dict, model: ActorCritic, frame_stack: int) -> None:
    """Stops with what to do about it if `ckpt` can't be loaded into `model`."""
    arch = ckpt.get("arch") or {}
    asked = {"hidden_size": model.hidden_size, "num_layers": model.num_layers}
    if (any(arch.get(k) != v for k, v in asked.items()) or arch.get("slot_dim", model.slot_dim) != model.slot_dim
            or arch.get("lstm_hidden", 0) != model.lstm_hidden):
        raise SystemExit(
            f"checkpoint architecture {arch} != requested "
            f"hidden_size={model.hidden_size} num_layers={model.num_layers} slot_dim={model.slot_dim} "
            f"lstm_hidden={model.lstm_hidden}; pass matching --hidden-size/--num-layers/--lstm "
            "(and kit) to resume, convert it with add_memory.py to add an LSTM, or --fresh to start over"
        )
    stacked = ckpt.get("frame_stack", 1)
    if stacked != frame_stack:
        raise SystemExit(
            f"checkpoint was trained with --frame-stack {stacked}, but this run asked "
            f"for {frame_stack}; pass --frame-stack {stacked} to resume, or --fresh to "
            "start over"
        )
    features.require_current_obs(ckpt, "checkpoint")
    obs_dim = model.trunk[0].in_features
    if (ckpt.get("obs_dim") or obs_dim) != obs_dim:
        raise SystemExit(
            f"checkpoint was trained with obs_dim={ckpt['obs_dim']}, but this code's observation "
            f"space is now obs_dim={obs_dim} (the feature set in features.py or the team-fight "
            "observation config changed since this checkpoint was saved); it can't be resumed "
            "as-is - pass --fresh to start a new run with the current observation space"
        )


def resume(checkpoint_dir: str, model: ActorCritic, optimizer: torch.optim.Optimizer, frame_stack: int) -> int:
    """Loads `latest.pt`, if there is one, into `model` and `optimizer`. Returns the first
    update left to do."""
    path = latest_checkpoint(checkpoint_dir)
    if not os.path.isfile(path):
        log.info("no checkpoint found at %s - starting fresh", path)
        return 1
    ckpt = torch.load(path, map_location=model.continuous_log_std.device, weights_only=False)
    _require_same_shape(ckpt, model, frame_stack)
    model.load_state_dict(ckpt["model_state_dict"])
    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    else:
        log.warning("checkpoint predates optimizer-state saving - Adam's momentum starts fresh")
    start_update = ckpt.get("update", 0) + 1
    log.info("resumed from %s at update=%d", path, start_update)
    return start_update


def load_teacher(path: str | None, flag: str, device: torch.device) -> ActorCritic | None:
    """The frozen policy given with `flag` to learn from, which has to do without a memory."""
    if not path:
        return None
    ckpt = torch.load(path, map_location=device, weights_only=False)
    features.require_current_obs(ckpt, flag)
    policy = policy_from_state(ckpt["model_state_dict"]).to(device).eval()
    if policy.recurrent:
        raise SystemExit(f"{flag} has to be a policy without an LSTM")
    return policy
