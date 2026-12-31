import math

import numpy as np

import features
from opponents import enemy0_offset
from probe_human import CRIT, PLAIN, SPRINT, ComboCounter, SwingKinds, Tracker


def _run(yaw_per_tick, rel=(0.0, 2.0), attack=False, ticks=200):
    t = Tracker(1)
    obs = np.zeros((1, features.OBS_DIM), dtype=np.float32)
    e = enemy0_offset()
    obs[0, e], obs[0, e + 2], obs[0, e + 4] = 1.0, rel[0], rel[1]
    for i in range(ticks):
        act = np.zeros((1, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        act[0, 2] = yaw_per_tick(i)
        act[0, 5] = attack
        t.update(obs, act, np.array([False]))
    return t.summary()


def test_a_constant_spin_is_counted():
    s = _run(lambda i: 0.2)
    assert s["spins_per_min"] > 30
    assert s["shakes_per_s"] == 0


def test_shaking_is_not_spinning():
    s = _run(lambda i: 0.1 * (-1) ** i)
    assert s["spins_per_min"] == 0
    assert s["shakes_per_s"] > 15


def test_facing_and_swing_accuracy():
    ahead = _run(lambda i: 0.0, attack=True)
    assert ahead["facing_pct"] == 100 and ahead["swing_on_target_pct"] == 100
    behind = _run(lambda i: 0.0, rel=(0.0, -2.0), attack=True)
    assert behind["lost_enemy_pct"] == 100 * 160 / 200 and ahead["lost_enemy_pct"] == 0
    assert behind["facing_pct"] == 0 and behind["swing_on_target_pct"] == 0
    far = _run(lambda i: 0.0, rel=(0.0, 8.0), attack=True)
    assert far["facing_pct"] == 100 and far["swing_on_target_pct"] == 0
    assert math.isclose(far["turn_deg_per_s"], 0.0)


def test_button_mashing_is_counted():
    t = Tracker(1)
    obs = np.zeros((1, features.OBS_DIM), dtype=np.float32)
    for i in range(100):
        act = np.zeros((1, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        act[0, 0] = 1.0  # steady strafe: one change, at the start
        act[0, 7] = 1.0  # use held: likewise
        act[0, 8] = i % 2  # sneak flickers every tick
        t.update(obs, act, np.array([False]))
    s = t.summary()
    assert (s["jump_pct"], s["sneak_pct"], s["use_pct"]) == (0, 50, 100)
    assert math.isclose(s["button_changes_per_s"], (99 + 2) / 5)


def _turn_back(rate):
    """The enemy is in front, then 180 deg behind; the view turns `rate` rad per tick."""
    t, off = Tracker(1), 0.0
    for i in range(100):
        off = math.pi if i == 10 else max(off - rate, 0.0) if i > 10 else 0.0
        obs = np.zeros((1, features.OBS_DIM), dtype=np.float32)
        e = enemy0_offset()
        obs[0, e], obs[0, e + 2], obs[0, e + 4] = 1.0, -3 * math.sin(off), 3 * math.cos(off)
        t.update(obs, np.zeros((1, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32), np.array([False]))
    return t.summary()["turn_back_pct"]


def test_turning_back_to_an_enemy_behind():
    assert _turn_back(0.15) == 100
    assert _turn_back(0.02) == 0


def test_combo_hits_are_hits_without_being_hit_back():
    c = ComboCounter(1)
    for dealt, taken in ((7, 0), (7, 0), (7, 0), (0, 7), (7, 0), (7, 7)):
        c.update(np.array([dealt]), np.array([taken]), np.array([False]), np.array([taken == 0]), np.array([taken != 0]))
    s = c.summary()
    assert s["longest_combo"] == 3
    assert math.isclose(s["combo_hit_pct"], 100 * 2 / 5)
    assert math.isclose(s["sprint_hit_pct"], 100 * 4 / 5)
    assert math.isclose(s["plain_hit_pct"], 100 * 1 / 5)


def _strafe(side, forward=lambda i: 1.0, ticks=200):
    t = Tracker(1)
    obs = np.zeros((1, features.OBS_DIM), dtype=np.float32)
    for i in range(ticks):
        act = np.zeros((1, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        act[0, 0], act[0, 1] = side(i), forward(i)
        t.update(obs, act, np.array([False]))
    return t.summary()


def test_one_sided_strafing_and_w_taps():
    assert _strafe(lambda i: 1.0)["strafe_one_side_pct"] == 100
    s = _strafe(lambda i: (-1) ** (i // 20), forward=lambda i: float(i % 10 > 0))
    assert s["strafe_one_side_pct"] == 50
    assert math.isclose(s["w_taps_per_s"], 1.9)  # tick 0 has nothing to release
    assert _strafe(lambda i: 0.0)["straight_forward_pct"] == 100


def test_a_hit_keeps_its_kind_until_the_late_damage_arrives():
    def obs(charge, sprint_ready):
        o = np.zeros((1, features.OBS_DIM), dtype=np.float32)
        o[0, 9], o[0, 29] = charge, sprint_ready
        return o

    no, yes = np.array([False]), np.array([True])
    for ready, swept, kind in ((1, no, SPRINT), (0, no, CRIT), (1, yes, PLAIN)):
        s = SwingKinds(1)
        assert s.update(obs(1.0, ready), obs(0.1, 0), swept)[0] == kind
        # With ping the damage comes now, and the sprint is over.
        assert s.update(obs(0.1, 0), obs(0.2, 0), no)[0] == kind
        assert s.update(obs(1.0, 0), obs(1.0, 1), no)[0] == kind, "fully charged, no swing"


def test_crits_are_told_from_sprint_hits_by_their_damage():
    c = ComboCounter(1)
    for damage, sprint in ((0.8, True), (0.8, True), (1.4, False), (0.8, False)):
        c.update(np.array([damage]), np.zeros(1), np.zeros(1, bool), np.array([sprint]), np.zeros(1, bool))
    assert c.summary()["crit_pct"] == 25.0
