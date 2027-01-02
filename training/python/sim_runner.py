"""The sim process a training run plays in, relaunched with rougher terrain as
`--terrain-curriculum-updates` asks for it."""

import os
import time

import features
from env import SelfPlayArenaEnv
from logging_setup import get_logger
from train_options import merge_sim_config, write_sim_config

log = get_logger(__name__)


class TerrainCurriculum:
    """Ramps the sim's `terrain_max_amplitude` from `start` up to the config
    target over the first `updates` PPO updates, in `stages` discrete steps.
    Each step is a fast sim relaunch (the model / optimizer stay in memory),
    so the policy learns flat movement first and only meets rough terrain
    once it can walk.
    """

    def __init__(self, base_config: dict, updates: int, start: float, stages: int):
        self.base = base_config
        self.target = float(base_config.get("terrain_max_amplitude", 3.0))
        self.updates = max(int(updates), 0)
        self.start = max(float(start), 0.0)
        self.stages = max(int(stages), 1)
        self.active = self.updates > 0 and self.start < self.target

    # Below this the terrain is treated as flat (`terrain_flat_only`), and no
    # amplitude the sim / observation ever sees drops under it (a 0 would
    # divide-by-zero the observation's amplitude normalization).
    _FLAT_THRESHOLD = 0.3

    def amplitude_for(self, update: int) -> float:
        if not self.active or update >= self.updates:
            return self.target
        frac = max(update - 1, 0) / max(self.updates, 1)
        step = min(int(frac * self.stages), self.stages - 1)
        raw = self.start + (self.target - self.start) * step / max(self.stages - 1, 1)
        return max(raw, self._FLAT_THRESHOLD)

    def config_for(self, update: int) -> tuple[dict, float]:
        amp = self.amplitude_for(update)
        cfg = {**self.base, "terrain_max_amplitude": amp}
        if amp <= self._FLAT_THRESHOLD:
            cfg["terrain_flat_only"] = True
        return cfg, amp


class SimRunner:
    """Owns the running sim: `env`, the config file it reads and its terrain `amplitude`."""

    def __init__(self, args) -> None:
        self._args = args
        self._curriculum = TerrainCurriculum(
            merge_sim_config(args),
            args.terrain_curriculum_updates,
            args.terrain_curriculum_start,
            args.terrain_curriculum_stages,
        )
        # A resumed run starts at a later update; `follow_curriculum` corrects it.
        config, self.amplitude = self._curriculum.config_for(1)
        self._config_path = write_sim_config(config)
        self.env: SelfPlayArenaEnv | None = None
        self._open = False
        if self._curriculum.active:
            log.info(
                "terrain curriculum: amplitude %.2f -> %.2f over the first %d updates in %d step(s)",
                self._curriculum.start, self._curriculum.target, self._curriculum.updates, self._curriculum.stages,
            )

    def start(self) -> SelfPlayArenaEnv:
        args = self._args
        self.env = SelfPlayArenaEnv(
            num_arenas=args.num_arenas,
            port=args.port,
            sim_binary=args.sim_binary,
            sim_config_path=self._config_path,
            seed=args.sim_seed if args.sim_seed is not None else args.seed,
        )
        self._open = True
        return self.env

    def follow_curriculum(self, update: int) -> bool:
        """Relaunches the sim if `update` needs another amplitude. Returns whether it did:
        every match starts over then."""
        if not self._curriculum.active:
            return False
        config, amplitude = self._curriculum.config_for(update)
        if abs(amplitude - self.amplitude) <= 1e-9:
            return False
        log.info("terrain curriculum: amplitude %.2f -> %.2f at update %d (sim relaunch)",
                 self.amplitude, amplitude, update)
        shape = (self.env.num_slots, features.OBS_DIM)
        self.close()
        time.sleep(0.2)  # let the UDP port free
        self._config_path, self.amplitude = write_sim_config(config), amplitude
        assert (self.start().num_slots, features.OBS_DIM) == shape, (
            "the terrain curriculum must not change the observation/action shape"
        )
        return True

    def stop(self) -> None:
        """Ends the sim, once. `env` keeps its config, which a last checkpoint still needs."""
        if self._open:
            self._open = False
            self.env.close()

    def close(self) -> None:
        """Ends the sim and removes its config file."""
        self.stop()
        if self._config_path and os.path.isfile(self._config_path):
            os.unlink(self._config_path)
