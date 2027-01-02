"""The command line of `train.py`: every flag, the sim config made from them, and how
many arenas fit this machine."""

import argparse
import json
import os
import tempfile

from env import CHECKPOINT_DIR, DEFAULT_SIM_BINARY
from logging_setup import get_logger

log = get_logger(__name__)

# CLI flag -> (config section, key). `None` section means a top-level key.
SIM_CONFIG_OVERRIDES = {
    "kit": (None, "kit"),
    "team_size": (None, "team_size"),
    "max_observed_enemies": (None, "max_observed_enemies"),
    "max_observed_teammates": (None, "max_observed_teammates"),
    "max_observed_projectiles": (None, "max_observed_projectiles"),
    "max_observed_crystals": (None, "max_observed_crystals"),
    "block_view_size": (None, "block_view_size"),
    "arena_radius": (None, "arena_radius"),
    "match_time": (None, "match_time_seconds"),
    "terrain_max_amplitude": (None, "terrain_max_amplitude"),
    "terrain_flat_only": (None, "terrain_flat_only"),
    "max_look_delta": (None, "max_look_delta"),
    "attack_reach": ("combat", "attack_reach"),
    "reward_per_hp_dealt": ("reward", "per_hp_dealt"),
    "reward_per_hp_taken": ("reward", "per_hp_taken"),
    "reward_win": ("reward", "win"),
    "reward_loss": ("reward", "loss"),
    "reward_sweep_penalty": ("reward", "sweep_penalty"),
    "reward_sprint_sweep_penalty": ("reward", "sprint_sweep_penalty"),
    "reward_chase_sweep_bonus": ("reward", "chase_sweep_bonus"),
    "reward_weak_hit_penalty": ("reward", "weak_hit_penalty"),
    "reward_free_hit_bonus": ("reward", "free_hit_bonus"),
    "random_start_exchange": (None, "random_start_exchange"),
    "random_start_effects": (None, "random_start_effects"),
    "random_start_spent": (None, "random_start_spent"),
    "reward_friendly_fire_penalty": ("reward", "friendly_fire_penalty"),
    "reward_approach_per_block": ("reward", "approach_per_block"),
    "reward_aim_bonus": ("reward", "aim_bonus"),
    "reward_draw_penalty": ("reward", "draw_penalty"),
    "reward_turn_penalty": ("reward", "turn_penalty"),
    "reward_turn_jerk_penalty": ("reward", "turn_jerk_penalty"),
    "reward_aim_error_penalty": ("reward", "aim_error_penalty"),
    "reward_swing_waste_penalty": ("reward", "swing_waste_penalty"),
    "reward_fidget_penalty": ("reward", "fidget_penalty"),
    "reward_jump_penalty": ("reward", "jump_penalty"),
    "reward_strafe_bias_penalty": ("reward", "strafe_bias_penalty"),
    "reward_combo_bonus": ("reward", "combo_bonus"),
    "reward_crit_bonus": ("reward", "crit_bonus"),
    "reward_deflect_bonus": ("reward", "deflect_bonus"),
}

# Default `--num-arenas` is derived from the detected CPU count rather than
# a single hardcoded number, so it's reasonable on both a laptop and a big
# training box instead of being tuned to whatever one machine it was last
# benchmarked on. The ratio comes from benchmarking throughput (raw sim,
# sim + policy forward pass, and the full train loop) across a sweep of
# --num-arenas on a 12-thread machine: env-steps/sec rose steeply up to
# ~256 arenas, then plateaued and started giving a little back past ~384 as
# the sim's rayon pool and the policy batch began contending for the same
# cores. The ratio and cap below sit *inside* that plateau on purpose - they
# used to be 20/thread capped at 512, which cost little extra throughput but
# a lot of RAM on many-core boxes (the PPO rollout buffer scales linearly
# with num_arenas). Bump `--num-arenas` explicitly if you have the memory
# and want to push past the plateau. See README.md's Configuration section.
_ARENAS_PER_CPU = 12
# Keep a small/limited machine from getting an unhelpfully tiny default...
_MIN_NUM_ARENAS = 32
# ...and cap a very large one at the near-flat part of the throughput curve
# so a big box doesn't silently allocate a multi-GB rollout buffer.
_MAX_NUM_ARENAS = 256
# Used only if the CPU count genuinely can't be read (see
# `detect_cpu_count`) - a modest value that should run fine on effectively
# any machine, not a performance target.
_FALLBACK_NUM_ARENAS = 64


def detect_cpu_count() -> int | None:
    """The number of CPUs actually available to this process, or `None` if
    it can't be determined. Prefers `os.sched_getaffinity` over
    `os.cpu_count()` where available (Linux only) since it reflects
    cgroup/container/taskset CPU limits - the number of cores this process
    can actually schedule onto - rather than the host's raw core count,
    which would over-estimate inside a limited container.
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()  # sched_getaffinity doesn't exist on macOS/Windows


# Rough per-(step, agent-slot) cost of the on-CPU PPO RolloutBuffer: the
# observation row plus the stored raw-continuous / binary / slot / logprob /
# reward / done / value columns, all float32 (~4 bytes). Used only for the
# startup RAM estimate and the `--max-ram` back-solve, so an over-estimate
# is the safe direction.
_ROLLOUT_BYTES_PER_SLOT_STEP = (256 + 20) * 4


def _parse_size(text: str) -> int:
    """`"3G"` / `"750M"` / `"512k"` / a bare byte count -> bytes."""
    t = text.strip().lower().rstrip("b")
    mult = {"k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}
    if t and t[-1] in mult:
        return int(float(t[:-1]) * mult[t[-1]])
    return int(t)


def _rollout_buffer_bytes(num_arenas: int, rollout_len: int) -> int:
    return rollout_len * (2 * num_arenas) * _ROLLOUT_BYTES_PER_SLOT_STEP


def resolve_num_arenas(explicit: int | None, rollout_len: int, max_ram: str | None) -> int:
    """Returns `explicit` unchanged if the user passed `--num-arenas`,
    otherwise derives a default from the detected CPU count (falling back
    to `_FALLBACK_NUM_ARENAS` if that can't be read at all) - see the
    module-level comment above `_ARENAS_PER_CPU`. `--max-ram` (when set and
    `--num-arenas` is not) further caps the result so the estimated rollout
    buffer fits the budget.
    """
    def _log_estimate(n: int) -> int:
        log.info(
            "PPO rollout buffer ~%.0f MB (rollout_len=%d x %d agent-slots) - lower --num-arenas / "
            "--rollout-len, or set --max-ram, if this is too much",
            _rollout_buffer_bytes(n, rollout_len) / 1024**2,
            rollout_len,
            2 * n,
        )
        return n

    if explicit is not None:
        return _log_estimate(explicit)

    cpu_count = detect_cpu_count()
    if not cpu_count:
        log.warning(
            "could not detect CPU count - falling back to --num-arenas=%d "
            "(pass --num-arenas explicitly to tune this for your machine)",
            _FALLBACK_NUM_ARENAS,
        )
        return _log_estimate(_FALLBACK_NUM_ARENAS)

    num_arenas = min(max(cpu_count * _ARENAS_PER_CPU, _MIN_NUM_ARENAS), _MAX_NUM_ARENAS)
    reason = f"{cpu_count} CPU thread(s) x ~{_ARENAS_PER_CPU}, clamped to [{_MIN_NUM_ARENAS}, {_MAX_NUM_ARENAS}]"

    if max_ram:
        budget = _parse_size(max_ram)
        fit = budget // (rollout_len * 2 * _ROLLOUT_BYTES_PER_SLOT_STEP)
        capped = max(_MIN_NUM_ARENAS, min(num_arenas, fit))
        if capped < num_arenas:
            reason = f"--max-ram {max_ram} fits ~{capped} arenas (was {num_arenas} from {reason})"
            num_arenas = capped

    log.info("auto-selected --num-arenas=%d (%s) - pass --num-arenas to override", num_arenas, reason)
    return _log_estimate(num_arenas)


def merge_sim_config(args) -> dict:
    """The `--sim-config <file>` contents (if any) merged with the individual
    `--arena-radius` / `--reward-*` / ... override flags. May be empty."""
    config: dict = {}
    if args.sim_config:
        with open(args.sim_config) as f:
            config = json.load(f)

    for flag, (section, key) in SIM_CONFIG_OVERRIDES.items():
        value = getattr(args, flag)
        if value is None or value is False:
            continue
        target = config.setdefault(section, {}) if section else config
        target[key] = value

    # These are real tri-states (unset / on / off), so they can't go through
    # the "skip falsy" loop above.
    if args.friendly_fire is not None:
        config["friendly_fire"] = args.friendly_fire
    if args.attribute_swapping is not None:
        config["attribute_swapping"] = args.attribute_swapping
    if args.natural_regen is not None:
        config["natural_regen"] = args.natural_regen
    if args.input_order is not None:
        config["input_order"] = args.input_order
    return config


def write_sim_config(config: dict) -> str | None:
    """Writes `config` to a temp JSON file for the sim's `--config`, or
    returns None if it's empty (the sim then uses its own defaults)."""
    if not config:
        return None
    fd, path = tempfile.mkstemp(prefix="sim_config_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f, indent=2)
    log.info("resolved sim config -> %s: %s", path, config)
    return path


def parse_args(description: str | None = None) -> argparse.Namespace:
    """The flags, with `num_arenas` filled in."""
    parser = argparse.ArgumentParser(description=description)
    _add_ppo_options(parser)
    _add_network_options(parser)
    _add_sim_options(parser)
    _add_loss_options(parser)
    _add_opponent_options(parser)
    _add_run_options(parser)
    args = parser.parse_args()
    args.num_arenas = resolve_num_arenas(args.num_arenas, args.rollout_len, args.max_ram)
    return args


def _add_ppo_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--num-arenas",
        type=int,
        default=None,
        help="parallel arenas (2 agents each). Default: auto-detected from this machine's CPU count "
        f"(~{_ARENAS_PER_CPU} arenas/thread, clamped to [{_MIN_NUM_ARENAS}, {_MAX_NUM_ARENAS}]; falls "
        f"back to {_FALLBACK_NUM_ARENAS} if the CPU count can't be read) - pass an explicit value to "
        "override, e.g. after benchmarking your own machine (see README's Configuration section).",
    )
    parser.add_argument(
        "--max-ram",
        type=str,
        default=None,
        help="RAM budget for the PPO rollout buffer, e.g. '3G', '750M'. When set and --num-arenas is "
        "not, the auto-detected arena count is capped so the estimated buffer fits (never below "
        f"{_MIN_NUM_ARENAS} arenas). The buffer scales linearly with num_arenas x rollout_len.",
    )
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument(
        "--sim-binary",
        type=str,
        default=DEFAULT_SIM_BINARY,
        help=f"path to the built Rust simulation binary (default: {DEFAULT_SIM_BINARY}, "
        "picking the .exe suffix automatically on Windows)",
    )
    parser.add_argument("--rollout-len", type=int, default=128, help="steps per agent before a PPO update")
    parser.add_argument("--total-updates", type=int, default=100_000)
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Adam learning rate - the step size for each weight update (default 3e-4, the standard "
        "PPO value; too high diverges, too low crawls). Linearly annealed to 0 over the run unless "
        "--no-anneal-lr.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="discount factor for future rewards (default 0.99). Lower = more myopic; at 0.99 a reward "
        "~100 steps out still carries ~37%% of its weight, which suits match lengths here.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE(lambda) bias/variance trade-off for advantage estimation (default 0.95). Toward 1.0 = "
        "lower bias / higher variance; toward 0 = the reverse. 0.95 is the usual PPO sweet spot.",
    )
    parser.add_argument(
        "--ppo-epochs",
        "--epochs",
        dest="ppo_epochs",
        type=int,
        default=2,
        help="how many optimization passes over each collected rollout (default 2). This is the "
        "single biggest lever on update wall-time (it scales linearly), and the sim is fast enough "
        "that collecting fresh experience is cheaper than squeezing every rollout dry - so 2 beats "
        "the classic 4 on wall-clock-to-skill here. Raise it (4-10) if you're data-limited rather "
        "than compute-limited, e.g. a much slower sim config or a tiny --num-arenas.",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=4096,
        help="samples per gradient step (default 4096). The rollout (rollout_len * 2 * num_arenas "
        "samples) is shuffled and split into chunks of this size each epoch.",
    )
    parser.add_argument(
        "--clip-ratio",
        type=float,
        default=0.2,
        help="PPO surrogate clip range (default 0.2, the canonical value) - caps how far one update "
        "can move the policy by clipping the probability ratio to [1-clip, 1+clip].",
    )
    parser.add_argument(
        "--value-coef",
        type=float,
        default=0.5,
        help="weight of the value-function loss in the total loss (default 0.5).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=0.5,
        help="global gradient-norm clip before each optimizer step (default 0.5) - guards against a "
        "single bad batch blowing up the weights.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed for Python/NumPy/Torch RNGs so a run is reproducible (default: nondeterministic). "
        "Also used as the sim's base seed when --sim-seed isn't given.",
    )


def _add_network_options(parser: argparse.ArgumentParser) -> None:
    net = parser.add_argument_group("network architecture (saved into the checkpoint)")
    net.add_argument(
        "--hidden-size",
        type=int,
        default=256,
        help="trunk width (default 256) - a balanced default: enough capacity for nuanced combat "
        "behaviour, still tiny enough that CPU rollout collection stays "
        "latency-bound. Changing this makes existing checkpoints unresumable (pass --fresh).",
    )
    net.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="trunk depth in Linear+Tanh blocks (default 2) - the standard actor-critic depth; deeper "
        "rarely helps a low-dim control task and slows every rollout step.",
    )
    net.add_argument(
        "--lstm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="give the policy a memory (default off): an LSTM beside the trunk that carries state "
        "across ticks for a whole match, unlike --frame-stack's fixed window. The PPO update replays "
        "each slot's rollout as a sequence. To give it to a policy that can already fight, convert "
        "the checkpoint with add_memory.py. Playable live with both azalea_bot and the mod.",
    )
    net.add_argument(
        "--lstm-hidden",
        type=int,
        default=256,
        help="LSTM hidden width when --lstm is set (default 256).",
    )
    net.add_argument(
        "--frame-stack",
        type=int,
        default=1,
        help="observations fed to the policy = the last N frames concatenated (default 1 = the "
        "memoryless MLP). N>1 gives the same trunk a short history for the latency-delayed, "
        "occlusion-limited view of other players, at N x the input width. Changing it makes existing "
        "checkpoints unresumable (pass --fresh). NOTE: live, only azalea_bot stacks frames; "
        "the mod doesn't yet, so train with 1 if you want to use /fight.",
    )


def _add_sim_options(parser: argparse.ArgumentParser) -> None:
    sim = parser.add_argument_group(
        "simulation config",
        "Written to a temp JSON file and passed to the sim's --config. "
        "Start from a full file with --sim-config and/or set individual knobs below.",
    )
    sim.add_argument("--sim-config", type=str, default=None, help="JSON file of SimConfig overrides")
    sim.add_argument("--sim-seed", type=int, default=None, help="sim base RNG seed (default: random)")
    sim.add_argument(
        "--kit",
        choices=["sword", "axe", "uhc", "pot", "nethop", "smp", "mace", "spear", "vanilla"],
        default=None,
        help="MCTiers kit (sim default: sword); 'vanilla' is crystal PvP. sim/src/kit.rs has what "
        "each one carries. The big kits need longer matches (--match-time) and more room (--arena-radius).",
    )
    sim.add_argument(
        "--attribute-swapping",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="model the vanilla MC-28289 attribute-swap bug: switching the held item on the same "
        "tick as an attack resolves the hit with the previous item's damage/speed/traits (sim "
        "default: on). --no-attribute-swapping disables it (as with --input-order modern).",
    )
    sim.add_argument(
        "--input-order",
        choices=["legacy", "modern"],
        default=None,
        help="client input resolution order (sim default: legacy = 26.4.1's 'hotbar->attack->use', "
        "so a same-tick swap+attack does an attribute swap and swapping is free). 'modern' = the "
        "26.2-pre-2 'attack->use->hotbar' order: attribute swapping is off and every hotbar swap "
        "costs a one-tick attack/use lockout.",
    )
    sim.add_argument(
        "--natural-regen",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="slow passive HP regen when not recently hurt (sim default: off; always off for the uhc kit)",
    )
    sim.add_argument(
        "--team-size",
        type=int,
        default=None,
        help="players per team: 1 = 1v1 duel (default), 2 = 2v2, 3 = 3v3, ... Each arena holds "
        "2*team_size policy slots. Changing this changes the observation size, so a checkpoint "
        "trained at one team size can't be resumed at another (use --fresh).",
    )
    sim.add_argument(
        "--friendly-fire",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="whether melee/sweep can hurt a teammate (sim default: on, vanilla-authentic). "
        "--no-friendly-fire makes allies immune to each other.",
    )
    sim.add_argument(
        "--max-observed-enemies",
        type=int,
        default=None,
        help="how many nearest living enemies each observation describes in full (sim default 3)",
    )
    sim.add_argument(
        "--max-observed-teammates",
        type=int,
        default=None,
        help="how many nearest living teammates each observation describes in full (sim default 2)",
    )
    sim.add_argument(
        "--max-observed-projectiles",
        type=int,
        default=None,
        help="how many nearest in-flight arrows each observation describes (sim default 2)",
    )
    sim.add_argument(
        "--max-observed-crystals",
        type=int,
        default=None,
        help="how many nearest end crystals each observation describes; above 0 the block grid also "
        "shows obsidian and anchors (sim default: 4 with --kit vanilla, else 0)",
    )
    sim.add_argument(
        "--block-view-size",
        type=int,
        default=None,
        help="side length (block columns) of the yaw-rotated block-grid view in each observation "
        "- lets the policy see terrain, placed blocks, water and lava (sim default 5; 0 to omit). "
        "Larger costs O(n^2) observation floats.",
    )
    sim.add_argument("--arena-radius", type=float, default=None)
    sim.add_argument("--match-time", type=float, default=None, help="match_time_seconds")
    sim.add_argument("--terrain-max-amplitude", type=float, default=None)
    sim.add_argument("--terrain-flat-only", action="store_true", help="force every arena flat")
    sim.add_argument(
        "--terrain-curriculum-updates",
        type=int,
        default=0,
        help="ramp terrain_max_amplitude from --terrain-curriculum-start up to the target (the "
        "sim config's terrain_max_amplitude, 3.0 by default) over the first N PPO updates, in "
        "--terrain-curriculum-stages discrete steps - each a fast sim relaunch (model/optimizer "
        "stay in memory). 0 = off (constant amplitude). Resuming a checkpoint past update N just "
        "trains at the full amplitude.",
    )
    sim.add_argument("--terrain-curriculum-start", type=float, default=0.0,
                     help="amplitude the curriculum starts flat-ish at (default 0.0 = flat).")
    sim.add_argument("--terrain-curriculum-stages", type=int, default=5,
                     help="number of discrete amplitude steps (sim relaunches) across the ramp.")
    sim.add_argument("--max-look-delta", type=float, default=None, help="per-step yaw/pitch clamp (radians)")
    _add_reward_options(sim)


def _add_reward_options(sim: argparse._ArgumentGroup) -> None:
    """Rewards, and how matches start."""
    sim.add_argument("--reward-per-hp-dealt", type=float, default=None)
    sim.add_argument("--reward-per-hp-taken", type=float, default=None)
    sim.add_argument("--reward-win", type=float, default=None)
    sim.add_argument("--reward-loss", type=float, default=None)
    sim.add_argument("--reward-sweep-penalty", type=float, default=None)
    sim.add_argument(
        "--reward-sprint-sweep-penalty",
        type=float,
        default=None,
        help="what a sprint sweep (charged hit with W still held after a sprint hit) costs instead of "
        "--reward-sweep-penalty (sim default: the same).",
    )
    sim.add_argument(
        "--reward-chase-sweep-bonus",
        type=float,
        default=None,
        help="(sim default 0 = off) extra reward for a sprint sweep on an enemy who is moving away: it pushes "
        "less than a sprint hit, so they stay in reach.",
    )
    sim.add_argument(
        "--reward-weak-hit-penalty",
        type=float,
        default=None,
        help="what a hit before the weapon recharged costs instead of --reward-sweep-penalty (sim default: the same).",
    )
    sim.add_argument(
        "--reward-free-hit-bonus",
        type=float,
        default=None,
        help="(sim default 0 = off) extra reward for a charged hit with no hit taken within 8 ticks before or "
        "after it; the victim loses the same, so trading blows earns nothing.",
    )
    sim.add_argument(
        "--random-start-exchange",
        type=float,
        default=None,
        help="chance (0..1) that a match starts in the middle of a fight: close together, running in, flying "
        "back or falling, with any attack charge (sim default 0).",
    )
    sim.add_argument(
        "--random-start-effects",
        type=float,
        default=None,
        help="chance (0..1) per player that the effects its kit starts with (pot) have a random part of their "
        "time left, so that it learns to renew them (sim default 0).",
    )
    sim.add_argument(
        "--random-start-spent",
        type=float,
        default=None,
        help="chance (0..1) per player that some or all of its potions for those effects are used up already, as "
        "late in a long match, so that it learns to fight on without them (sim default 0).",
    )
    sim.add_argument(
        "--reward-friendly-fire-penalty",
        type=float,
        default=None,
        help="reward subtracted per HP of damage dealt to a teammate (sim default 1.0)",
    )
    sim.add_argument(
        "--reward-approach-per-block",
        type=float,
        default=None,
        help="shaping (sim default 0 = off): reward per block the distance to the nearest enemy "
        "shrinks each tick. Potential-based, so it telescopes - the total per match is bounded by "
        "this x the starting distance and can't be farmed. Gives a policy that never lands a hit "
        "a gradient toward the fight (try ~0.05).",
    )
    sim.add_argument(
        "--reward-aim-bonus",
        type=float,
        default=None,
        help="shaping (sim default 0 = off): potential = bonus x cos(angle between the look ray and "
        "the enemy); the reward is its per-tick change (bounded by 2 x bonus per match). Teaches "
        "'face the enemy' before hits are frequent enough to teach it (try ~0.05).",
    )
    sim.add_argument(
        "--reward-draw-penalty",
        type=float,
        default=None,
        help="reward subtracted when a match ends with no winner (equal team HP - nobody landed a "
        "hit). Makes idle stand-offs cost something (sim default 0 = off; try ~2-5).",
    )
    sim.add_argument(
        "--reward-turn-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): penalty per radian the crosshair moves. Turning to "
        "face someone costs the same at any speed; spinning on the spot costs every tick.",
    )
    sim.add_argument(
        "--reward-turn-jerk-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): penalty per radian the turn rate changes between "
        "ticks - discourages shaky, snapping aim.",
    )
    sim.add_argument(
        "--reward-aim-error-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): per-tick penalty x (angle to the nearest enemy / pi). "
        "Unlike --reward-aim-bonus it doesn't telescope, so looking away keeps costing.",
    )
    sim.add_argument(
        "--reward-swing-waste-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): penalty per swing that hits nobody, and the uncharged "
        "share of it for a hit thrown before the weapon recharged. Makes holding attack a bad deal.",
    )
    sim.add_argument(
        "--reward-fidget-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): penalty per press or release of jump, sneak or use "
        "and per strafe or hotbar-slot change, plus a quarter of it per tick each button is held.",
    )
    sim.add_argument(
        "--reward-jump-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): penalty per jump off the ground, so jumping has to pay "
        "for itself. Like --reward-fidget-penalty, add it once the policy can fight: from a random "
        "start it teaches standing still.",
    )
    sim.add_argument(
        "--reward-strafe-bias-penalty",
        type=float,
        default=None,
        help="human-likeness (sim default 0 = off): per-tick penalty x how one-sided the last ~2 s of "
        "strafing were. Use it with --mirror-coef against always circling the same way.",
    )
    sim.add_argument(
        "--attack-reach",
        type=float,
        default=None,
        help="melee reach in blocks (sim default 3.0, like the live bot). If you set AZALEA_GUARD_REACH_MARGIN "
        "live, train with 3.0 minus that, or the policy hovers where its swings are blocked.",
    )
    sim.add_argument(
        "--reward-combo-bonus",
        type=float,
        default=None,
        help="(sim default 0 = off) extra reward for the 2nd, 3rd, ... melee hit in a row without being "
        "hit back: this times the hits already in the row (at most 3); the victim loses the same.",
    )
    sim.add_argument(
        "--reward-crit-bonus",
        type=float,
        default=None,
        help="(sim default 0 = off) extra reward per critical hit that did its full damage.",
    )
    sim.add_argument(
        "--reward-deflect-bonus",
        type=float,
        default=None,
        help="extra reward for a deflection, a sprint hit within 0.6 s of being hit: 30%% at once, the rest when "
        "another hit follows before the enemy hits back; costs the enemy the same (sim default 0 = off).",
    )


def _add_loss_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--explore-chance",
        type=float,
        default=0.0,
        help="keep the chance to jump, and to let go of sprint, at least this high per tick, so the policy "
        "can learn when they help although they usually don't, e.g. 0.01 (default 0 = off).",
    )
    parser.add_argument(
        "--mirror-coef",
        type=float,
        default=0.0,
        help="weight of a loss that makes the policy act the same with left and right swapped "
        "(default 0 = off).",
    )
    parser.add_argument(
        "--style-checkpoint",
        default=None,
        help="take on the footwork (movement keys, jump, sprint) of this checkpoint while training, "
        "e.g. a copy of a person made by clone_player.py (one without --lstm). --style-coef sets how strictly.",
    )
    parser.add_argument("--style-coef", type=float, default=0.3, help="weight of --style-checkpoint (default 0.3)")
    parser.add_argument(
        "--keep-effects-checkpoint",
        default=None,
        help="keep renewing strength, speed and regeneration like this checkpoint (one without --lstm, from "
        "teach_potions.py --effects-only), which training otherwise unlearns. --keep-effects-coef sets how strictly.",
    )
    parser.add_argument("--keep-effects-coef", type=float, default=0.1, help="weight of --keep-effects-checkpoint (default 0.1)")
    parser.add_argument(
        "--ent-coef",
        "--entropy-coef-start",
        dest="entropy_coef_start",
        type=float,
        default=0.01,
        help="entropy bonus coefficient at the start of training (default 0.01; higher = more "
        "exploration). Rewards the policy for keeping its action distribution spread out so it "
        "doesn't collapse onto one strategy before it has enough signal. Linearly annealed to "
        "--ent-coef-final over --total-updates.",
    )
    parser.add_argument(
        "--ent-coef-final",
        "--entropy-coef-end",
        dest="entropy_coef_end",
        type=float,
        default=0.001,
        help="entropy bonus coefficient by the final update - linearly annealed from "
        "--ent-coef over --total-updates. A fixed (non-annealed) coefficient "
        "leaves the entropy bonus permanently strong enough to keep rewarding "
        "randomness even after the policy has plenty of signal to commit to a more "
        "decisive strategy - in practice this looked like continuous actions (look "
        "direction especially) staying near pure noise and binary actions (jump/attack) "
        "hovering near a 50/50 coin flip every tick no matter how long training ran.",
    )


def _add_opponent_options(parser: argparse.ArgumentParser) -> None:
    league = parser.add_argument_group(
        "opponents / league",
        "Widen the self-play opponent beyond a live mirror of the current "
        "policy, so it doesn't converge to something only a copy of itself "
        "can't punish. The pool is persisted to <checkpoint-dir>/league/ and "
        "reloaded on resume (the scripted bot is always available); --fresh "
        "wipes it along with the checkpoints.",
    )
    league.add_argument(
        "--opponent-fraction",
        type=float,
        default=0.3,
        help="fraction of arenas whose team B is handed to an opponent (a frozen policy snapshot or "
        "the scripted bot) instead of the live policy; those slots are masked out of the PPO update. "
        "0 = pure self-play (the old behaviour).",
    )
    league.add_argument(
        "--scripted-opponent-prob",
        type=float,
        default=0.35,
        help="of the iterations that use an opponent, the probability it's the fixed scripted "
        "heuristic bot rather than a random pool snapshot (the rest fall back to self-play until the "
        "pool has its first snapshot).",
    )
    league.add_argument(
        "--opponent-pool-size",
        type=int,
        default=8,
        help="how many past policy snapshots the league keeps (oldest dropped). 0 disables snapshots "
        "(scripted-bot opponent only).",
    )
    league.add_argument(
        "--opponent-snapshot-every",
        type=int,
        default=25,
        help="PPO updates between freezing the current policy into the opponent pool.",
    )
    league.add_argument(
        "--pinned-opponents",
        default=None,
        metavar="DIR",
        help="directory of checkpoints that stay in the opponent pool for good, drawn more often the more "
        "they beat the learner (league.py puts its exploiters there).",
    )
    parser.add_argument(
        "--obs-noise",
        type=float,
        default=0.0,
        help="std-dev of gaussian noise added to every observation feature during rollout collection "
        "(the same noised observation is what the policy acts on AND what's stored, so PPO stays "
        "consistent - it just trains against a noisier POMDP). A small value (~0.01) is cheap "
        "sim-to-real robustness against the live bot's imperfect state estimation; large values hurt.",
    )
    league.add_argument(
        "--human-opponents",
        type=float,
        default=0.0,
        help="share of the opponents that get a person's hands: they react late, their aim drifts and they "
        "often swing too early, which costs them the charge (default 0 = off). Without them no enemy ever "
        "misses, and the policy can't learn to use the opening a miss leaves.",
    )


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="PPO updates between progress lines (and metrics rows). The rolling return / win-rate "
        "averages cover this window.",
    )
    parser.add_argument(
        "--metrics-csv",
        type=str,
        nargs="?",
        const="AUTO",
        default=None,
        help="also write the progress metrics (returns, win rates, losses, entropy, KL, clip "
        "fraction, steps/sec) as CSV - one row per logged update, at the same cadence as the "
        "console line. Bare --metrics-csv writes <checkpoint-dir>/metrics.csv; pass a path to "
        "choose the file. Appended to (under the existing header) on resume.",
    )
    parser.add_argument(
        "--tensorboard",
        type=str,
        nargs="?",
        const="AUTO",
        default=None,
        help="also log the same metrics to a TensorBoard event dir (needs `pip install "
        "tensorboard`; a missing package is warned about, not fatal). Bare --tensorboard uses "
        "<checkpoint-dir>/tb; pass a path to choose the dir.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=200,
        help="PPO updates between checkpoints (default 200). Each save writes `latest.pt` (the "
        "auto-resume point) and a numbered `policy_update_<n>.pt` history file. A checkpoint is "
        "also written once on exit (Ctrl+C / crash / finish) so an interrupted run isn't lost.",
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=3,
        help="how many numbered policy_update_*.pt snapshots to keep on disk (default 3). Older ones "
        "are pruned right after each save so the checkpoint dir doesn't grow without bound over a long "
        "run. `latest.pt` is never pruned. Set to 0 to keep every snapshot forever.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'auto' (default) picks the fastest accelerator present: CUDA/ROCm, Apple MPS, Intel XPU, "
        "DirectML, then CPU. Or force one: cuda / cpu / mps / xpu / directml (see python/device.py).",
    )
    parser.add_argument(
        "--anneal-lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="linearly decay the learning rate to 0 over --total-updates (on by default; "
        "--no-anneal-lr keeps it fixed). A decaying LR lets PPO keep making large early "
        "updates while settling into a stable policy later, which converges noticeably faster "
        "in practice than a fixed rate.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=0,
        help="intra-op CPU threads for torch DURING ROLLOUT COLLECTION (default 0 = auto: "
        "min(4, cpu_count - 1)). The policies and the Rust sim take turns, so torch can have nearly "
        "every core: with a pool of opponents on a 4-core server, 3 threads were 1.35x faster than 1. "
        "Set 1 to disable.",
    )
    parser.add_argument(
        "--update-threads",
        type=int,
        default=0,
        help="intra-op CPU threads for torch DURING THE PPO UPDATE + GAE (default 0 = auto: "
        "min(8, cpu_count - 2)). Unlike rollout, the update is a big batched matmul that the sim "
        "sits idle through, so it wants most of your cores - measured ~2.5x faster at 6 threads on "
        "a 12-core box (12 threads regresses from oversubscription). Ignored on GPU. Set 1 to "
        "disable and keep the old single-thread behaviour.",
    )
    parser.add_argument(
        "--pipeline-rollout",
        action="store_true",
        help="collect the next rollout on a background thread while the PPO update (GAE + "
        "backprop) runs on the main thread, instead of doing the two strictly back to back. "
        "Both halves already release the GIL for most of their work (env.step blocks on a "
        "socket recv; the PPO update is torch tensor ops), so this overlaps two otherwise- "
        "serial phases for close to free throughput. Off by default: it always keeps a "
        "second CPU copy of the policy for rollout collection (weights synced under a lock "
        "right after every update, same as the existing GPU collect_model split) - a small "
        "extra RAM/complexity cost that only pays off once the update is a meaningful "
        "fraction of wall-time (a big --num-arenas / --rollout-len, a slow --ppo-epochs, or "
        "a GPU update). Rollout collection then lags the training weights by up to one PPO "
        "update - the standard async-collection trade-off.",
    )
    parser.add_argument(
        "--compile",
        dest="compile_policy",
        action="store_true",
        help="wrap the policy in torch.compile(mode='reduce-overhead'). Speeds up both the rollout "
        "forward pass and the PPO update's re-evaluation, but the first update pays a multi-second "
        "compile and it depends on a working torch 2.x compiler toolchain - off by default.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete EVERY checkpoint in --checkpoint-dir (latest.pt and all numbered snapshots) and "
        "start a fresh randomly-initialized model. By default, if latest.pt exists, training resumes "
        "from it automatically (model + optimizer state + update count) - so stopping training (Ctrl+C, "
        "a crash, a reboot) and running the same command again continues where it left off instead of "
        "silently restarting from scratch. Pass --fresh to wipe it and start completely over.",
    )
