"""Opponent pool + a scripted heuristic bot for self-play training.

Plain shared-policy self-play only ever faces a *live copy of itself*, so it
converges to whatever beats that exact mirror - frequently something a human
reads instantly (a fixed strafe rhythm, always-crit spacing, predictable
shield habits), because self-play never trains against being exploited.

This module widens the opponent distribution:

  * `OpponentPool` keeps a rolling set of frozen past snapshots of the
    policy (league-style), and
  * `ScriptedOpponent` is a fixed, never-trained heuristic bot.

`train.py` may hand one team in a fraction of the arenas to opponents drawn
from here (`MatchOpponents`: a new draw for every match, kept until that match
ends); those slots' transitions are masked out of the PPO update (see `ppo_agent.ppo_update(sample_mask=...)`). Win-rate
against the scripted bot is a real, non-circular strength signal - unlike
self-play win-rate, which is ~50% by construction.

The scripted bot and the snapshot nets both consume the *processed*
observation matrix (`features.wire_batch_to_obs` output) and
return raw action rows in `sim/src/protocol.rs::Action` wire order, exactly
what `env.step` expects.
"""

from __future__ import annotations

import glob
import math
import os

import numpy as np
import torch

import features
from ppo_agent import PolicyStack, policy_from_state, sample_actions

from logging_setup import get_logger

log = get_logger(__name__)


def enemy0_offset() -> int:
    """Index of the nearest-enemy block in a processed observation row."""
    return features.others_offset()


# How a `ScriptedOpponent` fights:
#   basic  - walk up, strafe, swing whenever recharged (the fixed yardstick)
#   combo  - sprint in, land sprint hits at the edge of reach, let go of W
#            after each hit to keep the distance (W-tap); never jumps
#   crit   - jump next to the enemy and swing on the way down
#   select - hang back just out of reach, then strike right after being hit
#            or while the enemy is in the air
#   punish - chase the enemy, and after each hit taken keep the swing for a
#            critical hit while falling from the knockback
#   idle   - do nothing at all, like somebody away from the keyboard
#   deflect - run in sprinting and answer every hit taken with a sprint hit at
#            once, half of the time with a jump reset (jump as the hit arrives,
#            which cancels most of its knockback)
#   flyout - after its own hit, jump away backwards, then come back at full sprint
#   lunge  - sprint-jump into reach for a sprint hit from the air, W-tap, and again
#   double - after its own hit, jump at once for a critical hit on the way down,
#            which beats somebody who tries to punish crit
#   jumpreset - like combo, but jumps when the enemy's next hit is due, which
#            cancels its knockback; a delayed hit catches it in the air
#   bait   - runs in, holds S just before reach so the enemy's hit misses, then strikes
#   wait   - stays out of reach, lunges for a crit at whoever comes, and flies out again
#   uppercut - sprint hits while rising from a jump, S-tap in the air
#   hop    - small hops (never jump and W together) with sprint hits while falling
#   sweep  - never lets go of W: a sprint hit, then sprint sweeps and crits
#   weak   - squeezes a weak hit in between the charged ones
SCRIPTED_STYLES = ("basic", "combo", "crit", "select", "punish", "idle", "deflect", "flyout", "lunge", "double",
                   "jumpreset", "bait", "wait", "uppercut", "hop", "sweep", "weak")

# Which strafe key a `ScriptedOpponent` holds near its enemy ("basic" ignores it):
#   own   - whatever the style does by itself
#   right / left - always the same key
#   same  - the key the enemy is holding, so both circle the same way
#   track - the opposite key, which keeps it in front of the enemy
STRAFE_HABITS = ("own", "right", "left", "same", "track")

# What a `ScriptedOpponent` does with its splash potions, in kits that have them:
#   rush  - heals at its feet when low, without leaving the fight
#   run   - turns around and runs while it is low, and heals on the way
#   save  - heals only when nearly dead
#   waste - heals after a few hits already, so it runs out early
#   none  - never uses one
# All but "none" also renew strength, speed and regeneration, and refill their hotbar.
POTION_HABITS = ("rush", "run", "save", "waste", "none")
_HEAL_BELOW = np.array([0.45, 0.6, 0.25, 0.8, 0.0], dtype=np.float32)  # share of full health


def _throw_potions(obs: np.ndarray, habit: np.ndarray, rows: np.ndarray, heal: bool = True) -> np.ndarray:
    """Lets action `rows` of players with splash potions use them, in place.

    A potion breaks where it lands, so the thrower looks down first. The one in the off-hand
    goes first, with the sword still in hand. Selecting one on the hotbar and throwing it
    takes one tick and leaves an empty slot; others get there by hotkey, and the slot
    action 0 of every other tick takes the sword again.

    Strength, speed and regeneration are up to `_renew_effects`, and without `heal` nothing
    else happens. Returns in which rows a potion is due."""
    have = {item: obs[:, features.inventory_offset() + item - 1] > 0 for item in features.SPLASH_EFFECTS}
    user = (habit != POTION_HABITS.index("none")) & np.any(list(have.values()), axis=0)
    if not user.any():
        return user
    e = enemy0_offset()
    present, rel_x, rel_z = obs[:, e] > 0.5, obs[:, e + 2], obs[:, e + 4]
    far = ~present | (np.hypot(rel_x, rel_z) > 4.0)
    hotbar = features.hotbar_items(obs)
    selected = np.rint(obs[:, features.SELF_SLOT] * (features.HOTBAR_SLOTS - 1)).astype(int)
    held = hotbar[np.arange(len(obs)), selected]

    low = user & heal & (obs[:, 0] < _HEAL_BELOW[habit])
    want = np.where(low & have[features.SPLASH_HEALING], features.SPLASH_HEALING, 0)

    # One at a time: the last one may still be falling.
    p = features.projectiles_offset()
    falling = (obs[:, p] > 0.5) & (np.linalg.norm(obs[:, p + 1 : p + 4], axis=1) < 3.0)
    on_bar = (hotbar == want[:, None]) & (want > 0)[:, None]
    # Right-clicking with the sword throws what the off-hand holds.
    off_hand = (want > 0) & (features.off_hand_item(obs) == want)
    pitch = np.arctan2(obs[:, ScriptedOpponent._PITCH_SIN], obs[:, ScriptedOpponent._PITCH_COS])
    aiming = off_hand | on_bar.any(1)
    throw = aiming & (pitch > 1.0) & ~falling
    cap = min(ScriptedOpponent._MAX_TURN, float(features.active_constants().max_look_delta))
    rows[:, 3] = np.where(aiming, np.clip(1.35 - pitch, -cap, cap), rows[:, 3])
    rows[:, 5] = np.where(aiming, 0.0, rows[:, 5])
    rows[:, 7] = np.where(aiming, throw, rows[:, 7])
    rows[:, 9] = np.where(throw & ~off_hand, on_bar.argmax(1), rows[:, 9])

    # A potion that is needed now but still in the inventory goes to an empty slot, or
    # to the last one. Out of reach, empty slots are refilled with healing.
    empty = hotbar == 0
    bring = (want > 0) & ~aiming
    spare = features.healing_count(obs) > (hotbar == features.SPLASH_HEALING).sum(1) + (features.off_hand_item(obs) == features.SPLASH_HEALING)
    refill = user & heal & (want == 0) & far & empty.any(1) & spare
    slot = np.where(empty.any(1), empty.argmax(1), features.HOTBAR_SLOTS - 1)
    ready = (held == 0) | (selected == slot)
    hotkey = features.HOTBAR_SLOTS + np.where(bring, want, features.SPLASH_HEALING)
    rows[:, 9] = np.where(bring | refill, np.where(ready, hotkey, slot), rows[:, 9])

    flee = low & have[features.SPLASH_HEALING] & (habit == POTION_HABITS.index("run")) & present
    rows[:, 2] = np.where(flee, np.clip(np.arctan2(rel_x, -rel_z), -cap, cap), rows[:, 2])
    rows[:, 1], rows[:, 6] = np.where(flee, 1.0, rows[:, 1]), np.where(flee, 1.0, rows[:, 6])
    rows[:, 5] = np.where(flee, 0.0, rows[:, 5])
    hurt = have[features.SPLASH_HEALING] & (obs[:, 0] < _HEAL_BELOW[habit])
    return (want > 0) | _renew_effects(obs, user, hurt, rows)


_DOWN = 0.8  # pitch beyond which the thrower counts as looking down
_READY = 0.4  # pitch while fetching: on the way down, but clearly not there yet


def _renew_effects(obs: np.ndarray, user: np.ndarray, hurt: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Lets action `rows` renew the effects that ran out, all in one go: take a slot other than
    the sword's, hotkey a potion into it, look down, throw, hotkey the next one, and only then
    take the sword again. Players that are `hurt` heal first. Returns in which rows it does.

    A policy without a memory copies this, so every step follows from what it sees: the item
    in hand, the view and the potions left. Your own falling potion isn't visible. So the
    most plentiful potion goes first, which is never the one just thrown, and with as few
    left of it as of the others (those that ran out don't count), the round is over."""
    items = [item for item, effect in features.SPLASH_EFFECTS.items() if effect is not None]
    left = obs[:, [features.inventory_offset() + item - 1 for item in items]]
    missing = obs[:, [features.effects_offset() + features.SPLASH_EFFECTS[item] for item in items]] <= 0
    usable = missing & (left > 0)
    # Strength before speed before regeneration when there are equally many.
    best = np.argmax(np.where(usable, left - 1e-4 * np.arange(len(items)), -1.0), axis=1)
    want = np.where(user & usable.any(1), np.array(items)[best], 0)

    every = np.arange(len(obs))
    hotbar = features.hotbar_items(obs)
    selected = np.rint(obs[:, features.SELF_SLOT] * (features.HOTBAR_SLOTS - 1)).astype(int)
    held = hotbar[every, selected]
    pitch = np.arctan2(obs[:, ScriptedOpponent._PITCH_SIN], obs[:, ScriptedOpponent._PITCH_COS])
    down, with_sword = pitch > _DOWN, selected == 0
    in_hand = (want > 0) & (held == want)
    due = in_hand | ((want > 0) & ~hurt)
    # Looking down without a potion: one was just thrown. Go on with the next, or take the
    # sword and look up again, by which time the last one has landed.
    fewest = np.where(left > 0, left, np.inf).min(1)
    more = ~with_sword & (left[every, best] > fewest + 1e-4)
    finished = down & ~in_hand & ~more

    on_bar = hotbar == want[:, None]
    empty = hotbar == 0
    empty[:, 0] = False  # the sword's slot
    slot = np.where(empty.any(1), empty.argmax(1), features.HOTBAR_SLOTS - 1)
    ready = ~with_sword & ((held == 0) | (selected == slot))
    fetch = np.where(on_bar.any(1), on_bar.argmax(1), np.where(ready, features.HOTBAR_SLOTS + want, slot))
    cap = min(ScriptedOpponent._MAX_TURN, float(features.active_constants().max_look_delta))
    # Not all the way down before the potion is there, or it would look like one was thrown.
    target = np.where(in_hand | (down & more), 1.35, _READY)
    rows[:, 3] = np.where(due, np.clip(target - pitch, -cap, cap), rows[:, 3])
    rows[:, 5] = np.where(due, 0.0, rows[:, 5])
    rows[:, 7] = np.where(due, in_hand & (pitch > 1.0), rows[:, 7])
    rows[:, 9] = np.where(due, np.where(in_hand, selected, np.where(finished, 0, fetch)), rows[:, 9])
    return due


def sword_back(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(slot action, whether it is needed)` to get a sword back to the first slot that a
    potion hotkey or the swap-hands key took off the hotbar."""
    sword = features.SWORD
    lost = (obs[:, features.inventory_offset() + sword - 1] > 0) & ~(features.hotbar_items(obs) == sword).any(1)
    fetch = np.where(features.off_hand_item(obs) == sword, features.HOTBAR_ACTION_DIM - 1, features.HOTBAR_SLOTS + sword)
    return np.where(obs[:, features.SELF_SLOT] > 0, 0, fetch), lost


def potion_lesson(obs: np.ndarray, heal: bool = True) -> np.ndarray:
    """What the "rush" habit would do with its potions in each row of policy inputs, for
    `teach_potions.py`: `[rows, 5]` with whether a potion is due (being fetched or
    thrown), whether it is time to look down for it, the slot action, the use button,
    and the pitch action (-1 to 1). Without `heal`: only for strength, speed and regeneration.

    A sword that is no longer on the hotbar comes back first, which also counts as due."""
    rows = np.zeros((len(obs), features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
    rows[:, 5] = 1.0  # let go of only while looking down for a throw
    due = _throw_potions(obs, np.full(len(obs), POTION_HABITS.index("rush")), rows, heal)
    pitch = rows[:, 3] / float(features.active_constants().max_look_delta)
    slot, lost = sword_back(obs)
    due, rows[:, 5] = due | lost, np.where(lost, 1.0, rows[:, 5])
    rows[:, 7], rows[:, 9] = np.where(lost, 0.0, rows[:, 7]), np.where(lost, slot, rows[:, 9])
    return np.stack([due, rows[:, 5] == 0, rows[:, 9], rows[:, 7], pitch], axis=1).astype(np.float32)


class ScriptedOpponent:
    """Face the nearest enemy, close the gap, strafe, and swing when it is in
    reach with the attack recharged. Deliberately mediocre and *fixed* - a
    yardstick, not a target. Stateless except for a step counter that drives
    the strafe oscillation. `styles` are dealt out over the rows in turn, `habits`
    over the rounds of styles, so every combination comes up. `potions` go by row.
    """

    # Processed-obs indices that do not move with the team-observation config
    # (they are inside the fixed leading self block).
    _VEL_Y, _PITCH_SIN, _PITCH_COS, _GROUND, _ATK_CD, _HURT = 2, 6, 7, 8, 9, 16
    # Cap the turn per tick to a human-ish rate so the bot can be out-strafed
    # - the point is a beatable, non-adaptive curriculum opponent, not an
    # aimbot yardstick.
    _MAX_TURN = 0.6

    def __init__(self, styles: tuple = ("basic",), habits: tuple = ("own",),
                 potions: tuple = ("rush",)) -> None:
        self._t = 0
        self._potions = np.array([POTION_HABITS.index(p) for p in potions])
        self._styles = [SCRIPTED_STYLES.index(s) for s in styles]
        self._habits = [STRAFE_HABITS.index(h) for h in habits]

    def actions(self, obs: np.ndarray, styles: np.ndarray | None = None) -> np.ndarray:
        """`obs`: `[n, obs_dim]` processed observations; `styles`: each row's
        index into `SCRIPTED_STYLES`, instead of dealing them out. Returns
        `[n, ACTION_FLOATS_PER_SLOT]` float32 action rows (look deltas already
        in radians and clamped, like `env.step` expects)."""
        obs = np.asarray(obs, dtype=np.float32)
        n = obs.shape[0]
        self._t += 1

        e = enemy0_offset()
        present = obs[:, e] > 0.5
        rel_x, rel_y, rel_z = obs[:, e + 2], obs[:, e + 3], obs[:, e + 4]
        horiz = np.hypot(rel_x, rel_z)
        self_pitch = np.arctan2(obs[:, self._PITCH_SIN], obs[:, self._PITCH_COS])
        atk_cd = obs[:, self._ATK_CD]
        max_look = float(features.active_constants().max_look_delta)

        # Turn to face: yaw 0 faces +z and +yaw turns toward -x, while rel_x
        # is the rightward offset - so the yaw change toward the enemy is
        # atan2(-rel_x, rel_z) (atan2 handles an enemy that's behind).
        want_yaw = np.arctan2(-rel_x, rel_z)
        want_pitch = np.arctan2(-rel_y, np.maximum(horiz, 0.1))
        turn_cap = min(self._MAX_TURN, max_look)
        yaw_delta = np.clip(want_yaw, -turn_cap, turn_cap)
        pitch_delta = np.clip(want_pitch - self_pitch, -turn_cap, turn_cap)

        # Range management: rush in, hold at the edge of reach, back off if
        # jammed right on top of the target.
        move_z = np.where(horiz > 2.6, 1.0, np.where(horiz < 1.7, -0.5, 0.15))
        strafe = 0.55 * np.sign(np.sin(0.06 * self._t + np.arange(n) * 2.399))
        move_x = np.where(horiz < 6.0, strafe, 0.0)

        attack = present & (horiz < 3.0) & (np.abs(rel_x) < 1.1) & (atk_cd > 0.85)
        sprint = present & (horiz > 3.5) & (move_z > 0.5)
        jump = (np.sin(0.9 * self._t + np.arange(n)) > 0.985) & present  # rare dodge hop

        style = np.array(self._styles)[np.arange(n) % len(self._styles)] if styles is None else styles
        ready = present & (horiz < 3.1) & (np.abs(rel_x) < 1.1) & (atk_cd > 0.9)
        side = np.sign(strafe)

        combo = style == SCRIPTED_STYLES.index("combo")
        reset = (atk_cd < 0.35) | (horiz < 1.8)  # just hit, or too close
        move_z = np.where(combo, np.where(reset, np.where(horiz < 2.4, -1.0, 0.0), 1.0), move_z)
        attack = np.where(combo, ready, attack)
        sprint = np.where(combo, present & ~reset, sprint)
        jump = jump & ~combo

        crit = style == SCRIPTED_STYLES.index("crit")
        grounded, falling = obs[:, self._GROUND] > 0.5, obs[:, self._VEL_Y] < -0.05
        attack = np.where(crit, ready & falling & ~grounded, attack)
        jump = np.where(crit, present & grounded & (horiz < 3.6) & (atk_cd > 0.5), jump)
        move_z = np.where(crit, np.where(horiz > 1.6, 1.0, 0.0), move_z)
        sprint = np.where(crit, present & (horiz > 4.0), sprint)

        select = style == SCRIPTED_STYLES.index("select")
        # Go in when just hit, when the enemy is in the air, or - so two
        # patient fighters don't wait forever - for part of every 4 s.
        go = (obs[:, self._HURT] > 0.45) | (rel_y > 0.3) | ((self._t + 7 * np.arange(n)) % 80 < 25)
        go = go & (atk_cd > 0.8)
        hold = np.where(horiz > 3.9, 1.0, np.where(horiz < 3.4, -1.0, 0.0))
        move_z = np.where(select, np.where(go, 1.0, hold), move_z)
        attack = np.where(select, ready, attack)
        sprint = np.where(select, present & go, sprint)
        jump = jump & ~select
        punish = style == SCRIPTED_STYLES.index("punish")
        # Run back in through the knockback, but not sprinting while falling next
        # to the enemy, which would cancel the crit. Jump after a hit that didn't
        # lift it.
        just_hit = obs[:, self._HURT] > 0.6
        attack = np.where(punish, ready & np.where(grounded, ~just_hit, falling), attack)
        move_z = np.where(punish, 1.0, move_z)
        sprint = np.where(punish, present & ~(falling & (horiz < 3.2)), sprint)
        jump = np.where(punish, present & grounded & just_hit & (atk_cd > 0.5), jump)

        deflect = style == SCRIPTED_STYLES.index("deflect")
        # W-tap after a hit; too close, S first, or the sprint hit won't get it away.
        tap = (atk_cd < 0.3) | ((horiz < 1.8) & (atk_cd < 0.8))
        resets = (self._t // 80 + np.arange(n)) % 2 == 0
        attack = np.where(deflect, ready, attack)
        move_z = np.where(deflect, np.where(tap, np.where(horiz < 2.2, -1.0, 0.0), 1.0), move_z)
        sprint = np.where(deflect, present & ~tap, sprint)
        jump = np.where(deflect, resets & present & grounded & (obs[:, self._HURT] > 0.9), jump)

        flyout = style == SCRIPTED_STYLES.index("flyout")
        # Out while the swing recharges, unless already far enough away to run up again.
        out = (atk_cd < 0.9) & (horiz < 4.5)
        attack = np.where(flyout, ready, attack)
        move_z = np.where(flyout, np.where(out, -1.0, 1.0), move_z)
        sprint = np.where(flyout, present & ~out, sprint)
        jump = np.where(flyout, out & present & grounded & (horiz < 3.2), jump)

        lunge = style == SCRIPTED_STYLES.index("lunge")
        tap = (atk_cd < 0.3) | (horiz < 1.8)
        attack = np.where(lunge, ready, attack)
        move_z = np.where(lunge, np.where(tap, np.where(horiz < 2.2, -1.0, 0.0), 1.0), move_z)
        sprint = np.where(lunge, present & ~tap, sprint)
        jump = np.where(lunge, present & grounded & ~tap & (horiz > 2.8) & (horiz < 4.5), jump)

        double = style == SCRIPTED_STYLES.index("double")
        attack = np.where(double, ready & (grounded | falling), attack)
        move_z = np.where(double, np.where(~grounded & (horiz < 2.4), -1.0, 1.0), move_z)
        sprint = np.where(double, present & grounded, sprint)
        jump = np.where(double, present & grounded & (atk_cd < 0.4) & (horiz < 3.5), jump)

        def play(name: str, z, hit, run, hop) -> None:
            nonlocal move_z, attack, sprint, jump
            rows = style == SCRIPTED_STYLES.index(name)
            move_z, attack = np.where(rows, z, move_z), np.where(rows, hit, attack)
            sprint, jump = np.where(rows, present & run, sprint), np.where(rows, present & hop, jump)

        hurt, rising = obs[:, self._HURT], obs[:, self._VEL_Y] > 0.05
        back = np.where(horiz < 2.4, -1.0, 0.0)  # S-tap when close, else W-tap
        play("jumpreset", np.where(reset, back, 1.0), ready, ~reset, grounded & (hurt > 0.4) & (hurt < 0.5) & (horiz < 3.6))
        dodge = (self._t + 7 * np.arange(n)) % 50 < 12
        play("bait", np.where((dodge & (horiz < 4.2)) | (atk_cd < 0.5), -1.0, 1.0), ready & ~dodge, ~dodge & (atk_cd >= 0.5), np.zeros(n, bool))
        out, come = (atk_cd < 0.9) & (horiz < 5.0), horiz < 4.0
        play("wait", np.where(out, -1.0, np.where(come, 1.0, np.where(horiz > 5.0, 1.0, 0.0))), ready & falling & ~grounded,
             ~out & grounded, grounded & come & (~out | (horiz < 3.2)))
        play("uppercut", np.where(atk_cd < 0.4, back, 1.0), ready & rising, atk_cd >= 0.4, grounded & (atk_cd > 0.8) & (horiz < 3.6))
        play("hop", np.where(grounded | (atk_cd < 0.3), 0.0, 1.0), ready & falling, ~grounded & (atk_cd >= 0.3), grounded & (horiz < 4.5))
        play("sweep", np.ones(n), ready, np.ones(n, bool), np.zeros(n, bool))
        squeeze = present & (horiz < 3.0) & (np.abs(rel_x) < 1.1) & (atk_cd > 0.4) & (atk_cd < 0.5)
        play("weak", np.where(horiz < 1.8, 0.0, 1.0), ready | squeeze, horiz > 1.8, np.zeros(n, bool))
        # Strafing at full speed throws off the comboer and the critters.
        plain = np.isin(style, [SCRIPTED_STYLES.index(s) for s in ("basic", "select", "idle")])
        move_x = np.where(~plain, 0.0, np.where(select & (horiz < 6.0), side, move_x))

        habit = np.array(self._habits)[np.arange(n) // len(self._styles) % len(self._habits)]
        # Facing each other, an enemy holding D drifts to our left.
        enemy_key = np.where(np.abs(obs[:, e + 5]) > 0.03, -np.sign(obs[:, e + 5]), 0.0)
        keys = np.select([habit == k for k in range(1, 5)], [np.ones(n), -np.ones(n), enemy_key, -enemy_key])
        use_habit = (habit > 0) & (style != SCRIPTED_STYLES.index("basic")) & (horiz < 6.0)
        move_x = np.where(use_habit, keys, move_x)

        # Wander when nothing is in view.
        no_enemy = ~present
        move_z = np.where(no_enemy, 0.25, move_z)
        move_x = np.where(no_enemy, 0.0, move_x)
        yaw_delta = np.where(no_enemy, 0.15, yaw_delta)
        pitch_delta = np.where(no_enemy, -self_pitch * 0.1, pitch_delta)

        rows = np.zeros((n, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        rows[:, 0] = move_x
        rows[:, 1] = move_z
        rows[:, 2] = yaw_delta
        rows[:, 3] = pitch_delta
        rows[:, 4] = jump
        rows[:, 5] = attack
        rows[:, 6] = sprint
        # use_item (7), sneak (8), held_slot (9) stay 0 (the default weapon) but for potions.
        _throw_potions(obs, self._potions[np.arange(n) % len(self._potions)], rows)
        rows[style == SCRIPTED_STYLES.index("idle")] = 0.0
        return rows


class HumanHands:
    """Gives opponents a person's hands. They act a few ticks late, their aim
    drifts, and they often click just before the enemy is in reach, which costs the
    charge. In recorded fights a person missed 51-54% of all charged swings and a
    trained policy 1%; with the ranges below a policy with these hands misses 57%. Against opponents that never miss, a policy can't learn to use the
    opening a miss leaves.

    `share` of the matches get such an opponent, each with its own delay, drift and
    habit, drawn from the ranges below."""

    DELAY = (1, 2)  # ticks, on top of the ping
    DRIFT = (0.05, 0.15)  # rad, spread of the aim error
    EARLY = (3.3, 3.8)  # clicks once the enemy is this close (blocks between the two)
    EAGER = 0.2  # chance per tick to click then
    _KEEP = 0.85  # how much of the drift is left after a tick
    _YAW, _ATTACK, _CHARGE = 2, 5, 9

    def __init__(self, rows: int, share: float, rng: np.random.Generator) -> None:
        self.share, self._rng = share, rng
        self.human = np.zeros(rows, dtype=bool)
        self._delay, self._t = np.zeros(rows, dtype=int), 0
        self._spread, self._early, self._drift = np.zeros(rows), np.zeros(rows), np.zeros(rows)
        self._past = np.zeros((self.DELAY[1] + 1, rows, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)

    def draw(self, rows: slice, can_be_human: bool) -> None:
        """A new opponent plays `rows`."""
        self._past[:, rows], self._drift[rows] = 0.0, 0.0
        self.human[rows] = can_be_human and self.share > 0 and self._rng.random() < self.share
        if self.human[rows].any():
            self._delay[rows] = self._rng.integers(self.DELAY[0], self.DELAY[1] + 1)
            self._spread[rows], self._early[rows] = self._rng.uniform(*self.DRIFT), self._rng.uniform(*self.EARLY)

    def apply(self, frame: np.ndarray, actions: np.ndarray) -> None:
        """Turn what the opponents want to do into what their hands do, in place."""
        if not self.human.any():
            return
        self._t = (self._t + 1) % len(self._past)
        self._past[self._t] = actions
        rows = np.nonzero(self.human)[0]
        late = self._past[(self._t - self._delay[rows]) % len(self._past), rows]
        drift = self._KEEP * self._drift[rows]
        drift += math.sqrt(1 - self._KEEP**2) * self._spread[rows] * self._rng.normal(size=rows.size)
        limit = features.active_constants().max_look_delta
        late[:, self._YAW] = np.clip(late[:, self._YAW] + drift - self._drift[rows], -limit, limit)
        self._drift[rows] = drift

        enemy = frame[rows, enemy0_offset():]
        ahead, side = enemy[:, 4], np.abs(enemy[:, 2])
        close = (enemy[:, 0] > 0.5) & (np.hypot(ahead, side) < self._early[rows]) & (side < 0.4 * ahead)
        click = (late[:, self._ATTACK] > 0.5) | (close & (self._rng.random(rows.size) < self.EAGER))
        # Waits for the charge, and then 2 = the click counts even at thin air.
        late[:, self._ATTACK] = np.where(click & (frame[rows, self._CHARGE] >= 0.9), 2.0, 0.0)
        actions[rows] = late


class OpponentPool:
    """A capped, rolling pool of frozen policy snapshots plus one shared
    `ScriptedOpponent`. Cheap: every opponent is one small CPU net, built the
    first time it is drawn.

    When `snapshot_dir` is set the pool is *persistent*: every `add_snapshot`
    mirrors the whole rolling set to `snapshot_dir/snapshot_<i>.pt`, and
    `load()` repopulates it on a resumed run so the league doesn't restart
    empty and spend ~`capacity * --opponent-snapshot-every` updates refilling.
    """

    _FILE_GLOB = "snapshot_*.pt"

    def __init__(
        self, capacity: int, snapshot_dir: str | None = None, pinned_dir: str | None = None
    ) -> None:
        """`pinned_dir`: checkpoints that stay in the pool for good (exploiters,
        see `league.py`); the ones that still beat the learner come up most. They
        may have a memory when the learner has none, and the other way round."""
        self.capacity = max(int(capacity), 0)
        self.snapshot_dir = snapshot_dir
        self._snapshots: list[dict] = []
        # Ready-to-play nets with the state dict they were built from, by its id()
        # (holding on to the dict keeps that id from being reused).
        self._models: dict[int, tuple[dict, torch.nn.Module]] = {}
        self._pinned: dict[str, dict] = {}
        self.pinned_loss: dict[str, float] = {}  # running share of matches lost to each
        for path in sorted(glob.glob(os.path.join(pinned_dir, "*.pt"))) if pinned_dir else []:
            name = os.path.basename(path)[: -len(".pt")]
            self._pinned[name] = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
            self.pinned_loss[name] = 0.5
        self.scripted = ScriptedOpponent(SCRIPTED_STYLES, STRAFE_HABITS, POTION_HABITS)
        self.scripted_loss = dict.fromkeys(SCRIPTED_STYLES, 0.5)  # share of matches not won against each style

    def __len__(self) -> int:
        return len(self._snapshots)

    def add_snapshot(self, model: torch.nn.Module) -> None:
        if self.capacity == 0:
            return
        sd = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
        self._snapshots.append(sd)
        if len(self._snapshots) > self.capacity:
            self._snapshots.pop(0)
        self.save()

    def save(self) -> None:
        """Mirror the current rolling set to `snapshot_dir` (no-op without one).
        Rewrites the small `snapshot_<i>.pt` files (a handful of tiny CPU
        state-dicts, written every `--opponent-snapshot-every` updates) and
        prunes any stale higher-index files left by a larger past pool."""
        if not self.snapshot_dir or self.capacity == 0:
            return
        os.makedirs(self.snapshot_dir, exist_ok=True)
        for i, sd in enumerate(self._snapshots):
            path = os.path.join(self.snapshot_dir, f"snapshot_{i:03d}.pt")
            tmp = path + ".tmp"
            torch.save(sd, tmp)
            os.replace(tmp, path)
        for path in glob.glob(os.path.join(self.snapshot_dir, self._FILE_GLOB)):
            name = os.path.basename(path)
            try:
                idx = int(name[len("snapshot_") : -len(".pt")])
            except ValueError:
                continue
            if idx >= len(self._snapshots):
                try:
                    os.remove(path)
                except OSError as e:
                    log.warning("could not prune stale league snapshot %s: %s", path, e)

    def load(self) -> int:
        """Repopulate the pool from `snapshot_dir`. Keeps the newest `capacity`
        snapshots (files sort oldest-first). Corrupt or arch-mismatched files
        are skipped with a warning. Returns the number loaded."""
        if not self.snapshot_dir or self.capacity == 0:
            return 0
        paths = sorted(glob.glob(os.path.join(self.snapshot_dir, self._FILE_GLOB)))
        loaded: list[dict] = []
        for path in paths[-self.capacity :]:
            try:
                loaded.append(torch.load(path, map_location="cpu", weights_only=True))
            except Exception as e:
                log.warning("skipping unreadable league snapshot %s: %s", path, e)
        self._snapshots = loaded
        if loaded:
            log.info("loaded %d opponent-league snapshot(s) from %s", len(loaded), self.snapshot_dir)
        return len(loaded)

    def choose(self, rng: np.random.Generator, scripted_prob: float) -> tuple[str, str | None, torch.nn.Module | None]:
        """Pick the opponent for one match, as `(kind, name, model)`.

        `kind` is "scripted" (`name` is then its fighting style, the ones that
        still beat the learner most often), "net", or - only when the pool is still empty and
        the scripted bot wasn't drawn - "none" (plain self-play). A "net" is a
        pinned opponent half of the time when there are both kinds; of the
        nets only those have a `name`, for `report`.
        """
        if rng.random() < scripted_prob:
            weights = np.array(list(self.scripted_loss.values())) + 0.1
            # More of "idle": only against somebody standing still can a policy circle
            # an enemy behind it without ever facing it.
            weights[SCRIPTED_STYLES.index("idle")] += 0.15
            return ("scripted", SCRIPTED_STYLES[int(rng.choice(len(weights), p=weights / weights.sum()))], None)
        snapshots = list(self._snapshots)  # --pipeline-rollout adds to it from another thread
        if self._pinned and (not snapshots or rng.random() < 0.5):
            names = list(self._pinned)
            weights = np.array([0.1 + self.pinned_loss[n] for n in names])
            name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
            return ("net", name, self._model(self._pinned[name]))
        if snapshots:
            return ("net", None, self._model(snapshots[int(rng.integers(len(snapshots)))]))
        return ("none", None, None)

    def _model(self, state_dict: dict) -> torch.nn.Module:
        """The net for a state dict of this pool, built once. Nets of snapshots
        that left the pool are dropped here (a running match keeps its own)."""
        if id(state_dict) not in self._models:
            current = {id(sd) for sd in (*self._snapshots, *self._pinned.values())}
            self._models = {k: m for k, m in self._models.items() if k in current}
            self._models[id(state_dict)] = (state_dict, policy_from_state(state_dict).eval())
        return self._models[id(state_dict)][1]

    def built_models(self) -> list[torch.nn.Module]:
        """The nets drawn so far that can be drawn again."""
        current = {id(sd) for sd in (*self._snapshots, *self._pinned.values())}
        return [m for k, (_, m) in self._models.items() if k in current]

    def report(self, kind: str, name: str | None, won: bool) -> None:
        """The learner's result of one whole match against the opponent `choose` gave."""
        if name is not None:
            loss = self.scripted_loss if kind == "scripted" else self.pinned_loss
            loss[name] += ((0.0 if won else 1.0) - loss[name]) / 200.0


class MatchOpponents:
    """Plays the opponent slots of the opponent arenas.

    Every arena draws its own opponent and keeps it until the match is over. (A
    match is several rollouts long: swapping opponents between rollouts meant
    the learner hardly ever played a whole match against an exploiter, and
    credited the result to whoever happened to be playing at the end.)

    "Rows" below are the opponent slots in slot order, `team_size` per arena.
    """

    def __init__(self, pool: OpponentPool, rng: np.random.Generator, scripted_prob: float,
                 num_arenas: int, team_size: int, to_actions, human_share: float = 0.0) -> None:
        """`to_actions(act_out, n)`: a policy's output as wire action rows.
        `human_share`: how many of the opponents get `HumanHands`."""
        self._pool, self._rng, self._scripted_prob = pool, rng, scripted_prob
        self._team_size, self._to_actions = team_size, to_actions
        self._num_arenas = num_arenas
        self._stack: PolicyStack | None = None
        self._hands = HumanHands(num_arenas * team_size, human_share, rng)
        self.restart()

    def restart(self) -> None:
        """New opponents everywhere (all matches were just reset)."""
        self._playing = [self._draw(arena) for arena in range(self._num_arenas)]
        self._plan = None
        # LSTM state of every opponent with a memory, by its id(): `(h, c)` over all rows.
        self._hidden: dict[int, tuple] = {}

    def _draw(self, arena: int):
        opponent = self._pool.choose(self._rng, self._scripted_prob)
        rows = slice(arena * self._team_size, (arena + 1) * self._team_size)
        # Nobody there ("none" is the live policy itself) or nobody at the keyboard.
        self._hands.draw(rows, can_be_human=opponent[0] != "none" and opponent[1] != "idle")
        return opponent

    def _rows(self, keep) -> np.ndarray:
        """Mask over the rows: those in arenas whose opponent passes `keep`."""
        return np.repeat(np.fromiter((keep(o) for o in self._playing), dtype=bool, count=self._num_arenas), self._team_size)

    def controlled(self) -> np.ndarray:
        """Mask over the rows: `False` where the live policy plays itself."""
        return self._current_plan()["controlled"]

    def _current_plan(self) -> dict:
        """Who plays which rows; worked out again only after a match has ended."""
        if self._plan is None:
            models = {id(o[2]): o[2] for o in self._playing if o[0] == "net"}
            rows_of = [(m, np.nonzero(self._rows(lambda o, m=m: o[2] is m))[0]) for m in models.values()]
            self._hidden = {
                id(m): self._hidden.get(id(m)) or m.zero_hidden(self._num_arenas * self._team_size)
                for m, _ in rows_of if m.recurrent
            }
            self._plan = {
                "controlled": self._rows(lambda o: o[0] != "none"),
                "scripted": self._rows(lambda o: o[0] == "scripted"),
                "styles": np.repeat([SCRIPTED_STYLES.index(o[1]) if o[0] == "scripted" else 0 for o in self._playing],
                                    self._team_size),
                "recurrent": [(m, rows) for m, rows in rows_of if m.recurrent],
            }
            if mlps := [(m, rows) for m, rows in rows_of if not m.recurrent]:
                self._plan["batch"] = self._batch(mlps)
        return self._plan

    def _batch(self, nets: list) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Lay the rows out as `[model, k]` for a `PolicyStack`: which row each place
        reads (row 0 where a model has fewer), which places count, and their rows."""
        known = {id(m) for m in self._stack.models} if self._stack else set()
        if any(id(m) not in known for m, _ in nets):
            # Everything the pool can draw, so this is rare, plus who is still playing.
            wanted = {id(m): m for m in (*self._pool.built_models(), *(m for m, _ in nets)) if not m.recurrent}
            self._stack = PolicyStack(list(wanted.values()))
        place = {id(m): i for i, m in enumerate(self._stack.models)}
        shape = (len(place), max(rows.size for _, rows in nets))
        index, used = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=bool)
        for model, rows in nets:
            index[place[id(model)], : rows.size] = rows
            used[place[id(model)], : rows.size] = True
        return torch.as_tensor(index), torch.as_tensor(used), index[used]

    def scripted_arenas(self) -> np.ndarray:
        return np.array([o[0] == "scripted" for o in self._playing], dtype=bool)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, frame: np.ndarray, actions: np.ndarray) -> None:
        """Overwrite `actions` (one line per row) wherever an opponent plays.
        `obs`: what a policy sees; `frame`: the latest single observation."""
        plan = self._current_plan()
        scripted = plan["scripted"]
        if scripted.any():
            # The whole batch, because a row's strafe habit follows from its position.
            actions[scripted] = self._pool.scripted.actions(frame, plan["styles"])[scripted]
        if "batch" in plan:
            index, used, rows = plan["batch"]
            out = self._stack.forward(obs[index])
            actions[rows] = self._to_actions(sample_actions(*(o[used] for o in out)), rows.size)
        for model, rows in plan["recurrent"]:  # one at a time
            h, c = self._hidden[id(model)]
            out = model.act(obs[rows], (h[:, rows], c[:, rows]))
            actions[rows] = self._to_actions(out, rows.size)
            h[:, rows], c[:, rows] = out["hidden"]
        self._hands.apply(frame, actions)

    def finish(self, arenas: np.ndarray, won: np.ndarray) -> None:
        """These arenas' matches ended (`won`: by the learner): draw new opponents."""
        self._plan = None
        for arena, learner_won in zip(arenas, won):
            # Beating a policy with a person's hands says nothing about how hard it is.
            if not self._hands.human[arena * self._team_size]:
                self._pool.report(*self._playing[arena][:2], bool(learner_won))
            self._playing[arena] = self._draw(arena)
            rows = slice(arena * self._team_size, (arena + 1) * self._team_size)
            for h, c in self._hidden.values():
                h[:, rows], c[:, rows] = 0.0, 0.0


def opponent_slot_mask(num_arenas: int, players_per_arena: int, opponent_fraction: float) -> np.ndarray:
    """Boolean `[num_slots]` mask, `True` for slots the *learner* controls.

    Team B (the second `players_per_arena // 2` slots) of the first
    `round(num_arenas * opponent_fraction)` arenas is handed to the opponent;
    every other slot stays with the learner.
    """
    num_slots = num_arenas * players_per_arena
    team_size = players_per_arena // 2
    learner = np.ones(num_slots, dtype=bool)
    n_opp = int(round(num_arenas * float(opponent_fraction)))
    for a in range(min(n_opp, num_arenas)):
        base = a * players_per_arena
        learner[base + team_size : base + players_per_arena] = False
    return learner
