"""Tests for `opponents.py`: the scripted heuristic bot's action shape and
sign conventions, the snapshot pool, the slot masks, and `ppo_update`'s
`sample_mask` actually dropping the masked slots."""

import numpy as np
import torch

import features
from opponents import (
    HumanHands,
    MatchOpponents,
    OpponentPool,
    POTION_HABITS,
    SCRIPTED_STYLES,
    STRAFE_HABITS,
    ScriptedOpponent,
    enemy0_offset,
    opponent_slot_mask,
)
from ppo_agent import ActorCritic, RolloutBuffer, ppo_update


def _obs_with_enemy(rel_x, rel_y, rel_z, n=1):
    obs = np.zeros((n, features.OBS_DIM), dtype=np.float32)
    obs[:, 7] = 1.0  # cos(self_pitch) = 1 -> pitch 0
    obs[:, 9] = 1.0  # attack fully recharged
    e = enemy0_offset()
    obs[:, e] = 1.0  # enemy present
    obs[:, e + 2] = rel_x
    obs[:, e + 3] = rel_y
    obs[:, e + 4] = rel_z
    return obs


def test_scripted_action_row_shape_and_range():
    rows = ScriptedOpponent().actions(_obs_with_enemy(0.5, 0.0, 4.0, n=6))
    assert rows.shape == (6, features.ACTION_FLOATS_PER_SLOT)
    assert rows.dtype == np.float32
    max_look = features.active_constants().max_look_delta
    assert np.all(np.abs(rows[:, 2]) <= max_look + 1e-6)  # yaw_delta clamped
    assert np.all(np.abs(rows[:, 3]) <= max_look + 1e-6)  # pitch_delta clamped
    assert set(np.unique(rows[:, 4:7]).tolist()) <= {0.0, 1.0}  # jump/attack/sprint are flags


def test_scripted_turns_toward_the_enemy():
    bot = ScriptedOpponent()
    # enemy to the left (rel_x > 0) -> turn left = negative yaw_delta.
    right = bot.actions(_obs_with_enemy(3.0, 0.0, 1.0))
    assert right[0, 2] < 0
    # enemy to the left -> positive yaw_delta.
    left = bot.actions(_obs_with_enemy(-3.0, 0.0, 1.0))
    assert left[0, 2] > 0
    # enemy above (rel_y > 0) -> look up = negative pitch_delta.
    up = bot.actions(_obs_with_enemy(0.0, 3.0, 1.0))
    assert up[0, 3] < 0


def test_scripted_attacks_only_in_reach_and_aimed():
    bot = ScriptedOpponent()
    close = bot.actions(_obs_with_enemy(0.2, 0.0, 1.5))
    far = bot.actions(_obs_with_enemy(0.2, 0.0, 8.0))
    assert close[0, 5] == 1.0
    assert far[0, 5] == 0.0


def test_scripted_no_enemy_still_produces_finite_wander():
    rows = ScriptedOpponent().actions(np.zeros((4, features.OBS_DIM), dtype=np.float32))
    assert np.all(np.isfinite(rows))
    assert np.all(rows[:, 5] == 0.0)  # never attacks with no enemy


def test_slot_masks_partition_opponent_arenas():
    # 10 arenas, 1v1 (2 slots each), 30% -> 3 opponent arenas.
    learner = opponent_slot_mask(10, 2, 0.3)
    assert learner.shape == (20,)
    assert (~learner).sum() == 3  # one opponent (team-B) slot per opponent arena
    # opponent arenas are the first 3: slots 1, 3, 5.
    assert list(np.nonzero(~learner)[0]) == [1, 3, 5]
    # a 2v2: team B is the last 2 of each 4-slot arena.
    learner4 = opponent_slot_mask(4, 4, 0.5)  # 2 opponent arenas
    assert list(np.nonzero(~learner4)[0]) == [2, 3, 6, 7]


def test_pool_snapshot_and_choice():
    def make():
        return ActorCritic(obs_dim=features.OBS_DIM, hidden_size=8, num_layers=1)

    pool = OpponentPool(capacity=2)
    rng = np.random.default_rng(0)
    # empty pool, no scripted draw -> "none"
    assert pool.choose(rng, scripted_prob=0.0)[0] == "none"
    # always scripted
    assert pool.choose(rng, scripted_prob=1.0)[0] == "scripted"

    m = make()
    pool.add_snapshot(m)
    pool.add_snapshot(m)
    pool.add_snapshot(m)  # capacity 2 -> oldest dropped
    assert len(pool) == 2
    kind, _, net = pool.choose(rng, scripted_prob=0.0)
    assert kind == "net" and isinstance(net, ActorCritic)


def test_pool_persists_and_reloads(tmp_path):
    def make():
        return ActorCritic(obs_dim=features.OBS_DIM, hidden_size=8, num_layers=1)

    d = str(tmp_path / "league")
    pool = OpponentPool(capacity=2, snapshot_dir=d)
    m = make()
    pool.add_snapshot(m)
    pool.add_snapshot(m)
    pool.add_snapshot(m)  # capacity 2 -> two files on disk, oldest dropped

    reloaded = OpponentPool(capacity=2, snapshot_dir=d)
    assert reloaded.load() == 2
    assert len(reloaded) == 2
    kind, _, net = reloaded.choose(np.random.default_rng(0), scripted_prob=0.0)
    assert kind == "net" and isinstance(net, ActorCritic)

    # shrinking the pool prunes stale higher-index files on the next save.
    smaller = OpponentPool(capacity=1, snapshot_dir=d)
    smaller.load()
    smaller.add_snapshot(m)
    assert OpponentPool(capacity=2, snapshot_dir=d).load() == 1


def test_ppo_update_sample_mask_drops_masked_slots():
    torch.manual_seed(0)
    T, N, obs_dim = 4, 6, features.OBS_DIM
    model = ActorCritic(obs_dim=obs_dim, hidden_size=8, num_layers=1)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: weights can't move
    buf = RolloutBuffer(T, N, obs_dim, torch.device("cpu"))
    for _ in range(T):
        obs = torch.randn(N, obs_dim)
        out = model.act(obs)
        buf.add(
            obs=obs,
            raw_cont=out["raw_cont"],
            binary_action=out["binary_action"],
            slot_action=out["slot_action"],
            logprob=out["logprob"],
            reward=np.zeros(N, dtype=np.float32),
            done=np.zeros(N, dtype=bool),
            value=out["value"],
        )
    adv, ret = buf.compute_gae(torch.zeros(N), gamma=0.99, gae_lambda=0.95)

    mask = torch.tensor([True, True, False, False, True, False])
    stats_masked = ppo_update(model, opt, buf, adv, ret, epochs=1, minibatch_size=1024, sample_mask=mask)
    stats_full = ppo_update(model, opt, buf, adv, ret, epochs=1, minibatch_size=1024)
    # both finite, and the masked pass genuinely ran on fewer samples
    # (different loss than the full pass on the same buffer).
    assert np.isfinite(stats_masked["policy_loss"]) and np.isfinite(stats_full["policy_loss"])
    assert stats_masked["value_loss"] != stats_full["value_loss"]


def test_styles_fight_differently():
    n = 4  # one row per style: basic, combo, crit, select
    obs = _obs_with_enemy(0.0, 0.0, 2.5, n=n)
    obs[:, 9] = 1.0  # recharged
    obs[:, 8] = 1.0  # on the ground
    basic, combo, crit, select = ScriptedOpponent(SCRIPTED_STYLES).actions(obs)
    assert basic[5] and combo[5] and combo[6], "the comboer lands a sprint hit"
    assert crit[4] and not crit[5], "the crit bot jumps first"
    obs[:, 8], obs[:, 2] = 0.0, -0.2
    assert ScriptedOpponent(SCRIPTED_STYLES).actions(obs)[2, 5], "and swings while falling"
    obs[:, 9] = 0.1
    rows = ScriptedOpponent(SCRIPTED_STYLES).actions(obs)
    assert rows[1, 1] <= 0 and not rows[1, 6], "the comboer lets go of W after a hit"
    assert rows[3, 1] < 0, "the hit-selector steps back out of reach"


def test_the_punisher_crits_while_falling_from_a_hit():
    obs = _obs_with_enemy(0.0, 0.0, 2.5)
    obs[:, 8], obs[:, 16] = 0.0, 0.8  # knocked into the air by a hit
    bot = ScriptedOpponent(("punish",))
    obs[:, 2] = 0.2
    assert not bot.actions(obs)[0, 5], "still rising: a hit now would be a plain one"
    obs[:, 2] = -0.2
    row = bot.actions(obs)[0]
    assert row[5] and row[1] > 0 and not row[6], "swings while falling, not sprinting"


def test_the_deflector_answers_a_hit_with_a_sprint_hit():
    obs = _obs_with_enemy(0.0, 0.0, 2.8, n=2)
    obs[:, 8], obs[:, 9], obs[:, 16] = 1.0, 1.0, 1.0  # on the ground, recharged, hit just now
    rows = ScriptedOpponent(("deflect",)).actions(obs)
    assert all(rows[:, 5]) and all(rows[:, 6]) and all(rows[:, 1] > 0), "sprint hits back at once"
    assert sorted(rows[:, 4]) == [0, 1], "one of the two with a jump reset"
    obs[:, 9], obs[:, 16] = 0.1, 0.0
    rows = ScriptedOpponent(("deflect",)).actions(obs)
    assert not rows[:, 6].any() and all(rows[:, 1] <= 0), "lets go of W after its own hit"


def test_the_flyout_leaves_after_its_hit_and_comes_back_sprinting():
    obs = _obs_with_enemy(0.0, 0.0, 2.5)
    obs[:, 8], obs[:, 9] = 1.0, 0.1  # on the ground, just swung
    bot = ScriptedOpponent(("flyout",))
    row = bot.actions(obs)[0]
    assert row[1] < 0 and row[4] and not row[6], "jumps away backwards"
    obs[:, 9] = 1.0
    row = bot.actions(obs)[0]
    assert row[1] > 0 and row[5] and row[6], "comes in for a sprint hit"


def test_the_lunger_hits_from_the_air():
    obs = _obs_with_enemy(0.0, 0.0, 3.6)
    obs[:, 8], obs[:, 9] = 1.0, 1.0  # on the ground, recharged, just out of reach
    row = ScriptedOpponent(("lunge",)).actions(obs)[0]
    assert row[4] and row[6] and row[1] > 0 and not row[5], "sprint-jumps in"
    obs = _obs_with_enemy(0.0, 0.0, 2.8)
    obs[:, 8], obs[:, 9] = 0.0, 1.0
    row = ScriptedOpponent(("lunge",)).actions(obs)[0]
    assert row[5] and row[6], "a sprint hit, not a critical one"


def test_the_double_critter_jumps_after_its_hit():
    obs = _obs_with_enemy(0.0, 0.0, 2.0)
    obs[:, 8], obs[:, 9] = 1.0, 0.1  # on the ground, just swung
    assert ScriptedOpponent(("double",)).actions(obs)[0, 4]
    obs[:, 8], obs[:, 9], obs[:, 2] = 0.0, 1.0, -0.2  # on the way down, recharged
    row = ScriptedOpponent(("double",)).actions(obs)[0]
    assert row[5] and not row[6] and row[1] < 0, "a critical hit while backing out"


def _act(style, dist, **me):
    """What a style does facing an enemy `dist` ahead: on the ground, recharged, unless `me` says otherwise."""
    at = {"up": 2, "ground": 8, "charge": 9, "hurt": 16}
    obs = _obs_with_enemy(0.0, 0.0, dist)
    for name, value in {"up": 0.0, "ground": 1.0, "charge": 1.0, "hurt": 0.0, **me}.items():
        obs[:, at[name]] = value
    bot = ScriptedOpponent((style,))
    bot._t = me.get("t", 20)
    row = bot.actions(obs)[0]
    return {"w": row[1], "jump": bool(row[4]), "hit": bool(row[5]), "sprint": bool(row[6])}


def test_the_jump_resetter_jumps_when_the_next_hit_is_due():
    assert _act("jumpreset", 2.5, hurt=0.45)["jump"]
    assert not _act("jumpreset", 2.5, hurt=0.8)["jump"] and not _act("jumpreset", 2.5)["jump"]


def test_the_baiter_backs_off_before_it_strikes():
    bot = ScriptedOpponent(("bait",))
    obs = _obs_with_enemy(0.0, 0.0, 2.9)
    obs[:, 8], obs[:, 9] = 1.0, 1.0
    rows = np.array([bot.actions(obs)[0] for _ in range(50)])
    back = rows[:, 1] < 0
    assert 5 < back.sum() < 20 and not rows[back, 5].any() and rows[~back, 5].all()


def test_the_waiter_lunges_only_at_who_comes_close():
    assert _act("wait", 4.5)["w"] == 0 and not _act("wait", 4.5)["jump"]
    lunge = _act("wait", 3.5)
    assert lunge["jump"] and lunge["w"] > 0 and not lunge["hit"]
    crit = _act("wait", 2.8, ground=0.0, up=-0.2)
    assert crit["hit"] and not crit["sprint"], "a critical hit"
    assert _act("wait", 2.8, charge=0.2)["w"] < 0, "flies out after its hit"


def test_uppercuts_hit_rising_and_hops_hit_falling():
    assert _act("uppercut", 3.2)["jump"]
    up, down = {"ground": 0.0, "up": 0.2}, {"ground": 0.0, "up": -0.2}
    assert _act("uppercut", 2.9, **up)["hit"] and _act("uppercut", 2.9, **up)["sprint"]
    assert not _act("uppercut", 2.9, **down)["hit"]
    assert _act("hop", 2.9, **down)["hit"] and _act("hop", 2.9, **down)["sprint"] and not _act("hop", 2.9, **up)["hit"]
    hop = _act("hop", 2.9)
    assert hop["jump"] and hop["w"] == 0, "never both keys at once"


def test_the_sweeper_never_lets_go_of_w_and_the_weak_hitter_hits_early():
    for charge in (0.1, 0.5, 1.0):
        row = _act("sweep", 2.5, charge=charge)
        assert row["w"] > 0 and row["sprint"] and row["hit"] == (charge == 1.0)
    assert _act("weak", 2.5, charge=0.45)["hit"] and not _act("weak", 2.5, charge=0.7)["hit"]


def test_strafe_habits_pick_the_key():
    obs = _obs_with_enemy(0.0, 0.0, 2.5, n=5)
    obs[:, enemy0_offset() + 5] = -0.1  # the enemy holds D: it drifts to our left
    keys = np.sign(ScriptedOpponent(("combo",), STRAFE_HABITS).actions(obs)[:, 0])
    assert list(keys) == [0, 1, -1, 1, -1]  # own, right, left, same, track


def test_pinned_opponents_that_win_come_up_most(tmp_path):
    def make():
        return ActorCritic(obs_dim=features.OBS_DIM, hidden_size=8, num_layers=1)

    for name in ("easy", "hard"):
        torch.save({"model_state_dict": make().state_dict()}, tmp_path / f"{name}.pt")
    pool = OpponentPool(capacity=0, pinned_dir=str(tmp_path))
    rng = np.random.default_rng(0)
    seen = {"easy": 0, "hard": 0}
    for _ in range(4000):
        kind, name, _ = pool.choose(rng, scripted_prob=0.0)
        assert kind == "net"
        seen[name] += 1
        pool.report(kind, name, won=name == "easy")
    assert pool.pinned_loss["easy"] < 0.05 and pool.pinned_loss["hard"] > 0.95
    assert seen["hard"] > 3 * seen["easy"] > 0


def test_scripted_styles_that_win_come_up_most():
    pool = OpponentPool(capacity=0)
    rng = np.random.default_rng(0)
    seen = dict.fromkeys(SCRIPTED_STYLES, 0)
    for _ in range(600 * len(SCRIPTED_STYLES)):
        kind, style, _ = pool.choose(rng, scripted_prob=1.0)
        seen[style] += 1
        pool.report(kind, style, won=style != "basic")
    assert pool.scripted_loss["basic"] > 0.95 and pool.scripted_loss["crit"] < 0.1
    assert seen["basic"] > 2 * seen["idle"] and seen["idle"] > seen["crit"] > 0


def test_a_scripted_arena_fights_in_the_style_it_drew():
    pool = _FixedPool([("scripted", "idle", None), ("scripted", "basic", None)])
    opp = MatchOpponents(pool, None, 1.0, num_arenas=2, team_size=1, to_actions=None)
    frame = _obs_with_enemy(0.0, 0.0, 2.5, n=2)
    actions = np.zeros((2, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
    opp.act(torch.as_tensor(frame), frame, actions)
    assert not actions[0].any() and actions[1, 5] == 1.0


def test_the_idle_style_does_nothing():
    assert not ScriptedOpponent(("idle",), STRAFE_HABITS).actions(_obs_with_enemy(1.0, 0.0, 2.5, n=5)).any()


def _constant_policy(slot):
    """A small policy that always selects the hotbar slot `slot`."""
    net = ActorCritic(obs_dim=4, hidden_size=8, num_layers=1)
    with torch.no_grad():
        net.slot_logits.bias[slot] = 1000.0
    return net


class _FixedPool:
    """Hands out the given opponents in order and records the reports."""

    def __init__(self, draws):
        self.draws, self.reports, self.scripted = list(draws), [], ScriptedOpponent()

    def choose(self, rng, scripted_prob):
        return self.draws.pop(0)

    def built_models(self):
        return []

    def report(self, kind, name, won):
        self.reports.append((kind, name, won))


def test_an_arena_keeps_its_opponent_until_its_match_ends():
    a, b, c = _constant_policy(1), _constant_policy(2), _constant_policy(3)
    pool = _FixedPool([("net", "a", a), ("net", "b", b), ("none", None, None), ("net", "c", c)])
    opp = MatchOpponents(pool, None, 0.0, num_arenas=3, team_size=2,
                         to_actions=lambda out, n: out["slot_action"].numpy().reshape(n, 1).astype(np.float32))

    def played():
        actions = np.zeros((6, 1), dtype=np.float32)  # 0 = left to the live policy
        opp.act(torch.zeros(6, 4), np.zeros((6, 4), dtype=np.float32), actions)
        return actions[:, 0].tolist()

    assert played() == [1, 1, 2, 2, 0, 0]
    assert played() == [1, 1, 2, 2, 0, 0]
    assert opp.controlled().tolist() == [True] * 4 + [False] * 2
    opp.finish(np.array([1]), np.array([True]))  # only the middle arena's match is over
    assert played() == [1, 1, 3, 3, 0, 0]
    assert pool.reports == [("net", "b", True)]


def test_a_dropped_snapshot_never_comes_back_as_a_later_one():
    def make():
        return ActorCritic(obs_dim=features.OBS_DIM, hidden_size=8, num_layers=1)

    pool = OpponentPool(capacity=1)
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = make()
        pool.add_snapshot(m)
        _, _, net = pool.choose(rng, scripted_prob=0.0)
        assert all(torch.equal(p, q) for p, q in zip(m.state_dict().values(), net.state_dict().values()))


def test_opponents_with_different_numbers_of_rows_each_get_their_own_net():
    nets = [_constant_policy(k) for k in (1, 2, 3)]
    order = [0, 1, 0, 2, 0, 1]  # which net plays which arena
    pool = _FixedPool([("net", None, nets[k]) for k in order])
    opp = MatchOpponents(pool, None, 0.0, num_arenas=6, team_size=1,
                         to_actions=lambda out, n: out["slot_action"].numpy().reshape(n, 1).astype(np.float32))
    actions = np.zeros((6, 1), dtype=np.float32)
    opp.act(torch.randn(6, 4), np.zeros((6, 4), dtype=np.float32), actions)
    assert actions[:, 0].tolist() == [k + 1 for k in order]


def test_policies_with_and_without_a_memory_play_side_by_side():
    plain = _constant_policy(1)
    recurrent = ActorCritic(obs_dim=4, hidden_size=8, num_layers=1, lstm_hidden=3)
    seen = []
    act = recurrent.act

    def spy(obs, hidden):
        seen.append(hidden[0][0, :, 0].tolist())
        return act(obs, hidden)

    recurrent.act = spy
    with torch.no_grad():
        recurrent.slot_logits.bias[2] = 1000.0
    pool = _FixedPool([("net", "a", plain), ("net", "b", recurrent), ("net", "b", recurrent), ("net", "b", recurrent)])
    opp = MatchOpponents(pool, None, 0.0, num_arenas=3, team_size=1,
                         to_actions=lambda out, n: out["slot_action"].numpy().reshape(n, 1).astype(np.float32))

    def play():
        actions = np.zeros((3, 1), dtype=np.float32)
        opp.act(torch.ones(3, 4), np.zeros((3, 4), dtype=np.float32), actions)
        return actions[:, 0].tolist()

    assert play() == play() == [1, 2, 2]
    opp.finish(np.array([2]), np.array([True]))
    assert play() == [1, 2, 2]
    assert seen[0] == [0.0, 0.0] and 0.0 not in seen[1], "remembers the match"
    assert seen[2][0] != 0.0 and seen[2][1] == 0.0, "and forgets it when it is over"


def _hands(rows, share=1.0):
    hands = HumanHands(rows, share, np.random.default_rng(0))
    for k in range(rows):
        hands.draw(slice(k, k + 1), can_be_human=True)
    return hands


def test_human_hands_are_late_and_never_click_without_charge():
    n = 200
    hands, frame = _hands(n), _obs_with_enemy(0.0, 0.0, 2.5, n=n)
    frame[:, 9] = 0.5
    seen = []
    for t in range(1, 6):
        actions = np.zeros((n, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        actions[:, 1], actions[:, 5] = t, 1.0
        hands.apply(frame, actions)
        seen.append(actions[:, 1])
        assert not actions[:, 5].any(), "waits for the charge"
    assert set(5 - seen[-1]) == {1, 2}, "one or two ticks late"
    frame[:, 9] = 1.0
    hands.apply(frame, actions)
    assert set(np.unique(actions[:, 5])) <= {0.0, 2.0} and actions[:, 5].any(), "and then clicks even at thin air"


def test_human_hands_swing_early_but_not_at_nobody():
    n = 400
    for z, early in ((3.4, True), (4.5, False), (-2.0, False)):
        frame = _obs_with_enemy(0.0, 0.0, z, n=n)
        frame[:, 9] = 1.0
        actions = np.zeros((n, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        _hands(n).apply(frame, actions)
        assert actions[:, 5].any() == early


def test_only_the_share_gets_human_hands_and_its_results_are_not_counted():
    draws = [("scripted", "basic", None), ("scripted", "idle", None), ("none", None, None)] * 200
    pool = _FixedPool(draws + draws)
    opp = MatchOpponents(pool, np.random.default_rng(0), 1.0, num_arenas=600, team_size=1, to_actions=None, human_share=0.4)
    human = opp._hands.human.copy()
    assert 0.3 < human[::3].mean() < 0.5 and not human[1::3].any() and not human[2::3].any()
    opp.finish(np.arange(600), np.ones(600, dtype=bool))
    assert len(pool.reports) == (~human).sum()


def _with_potions(hp, distance, pitch=0.0, n=1, buffs=True, off_hand=0):
    """Somebody with the pot kit, `hp` of 1 left, and an enemy `distance` ahead."""
    obs = _obs_with_enemy(0.0, 0.0, distance, n=n)
    obs[:, 0], obs[:, 6], obs[:, 7], obs[:, 30] = hp, np.sin(pitch), np.cos(pitch), off_hand / 16
    bar = features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    for slot, item in enumerate((1, 12, 12, 12, 12, 12, 12, 12, 12)):
        obs[:, bar + slot] = item / 16
    for item in features.SPLASH_EFFECTS:
        obs[:, features.inventory_offset() + item - 1] = 1.0 if item == features.SPLASH_HEALING else 3 / 16
    if buffs:
        obs[:, [features.effects_offset() + e for e in features.SPLASH_EFFECTS.values() if e is not None]] = 0.5
    return obs


def test_each_potion_habit_heals_at_its_own_moment():
    bot = lambda hp: ScriptedOpponent(("combo",), potions=POTION_HABITS).actions(_with_potions(hp, 2.5, 1.3, n=5))
    throws = lambda hp: dict(zip(POTION_HABITS, bot(hp)[:, 7] > 0.5))
    assert not any(throws(1.0).values())
    assert throws(0.7) == dict(rush=False, run=False, save=False, waste=True, none=False)
    assert throws(0.4) == dict(rush=True, run=True, save=False, waste=True, none=False)
    assert throws(0.1) == dict(rush=True, run=True, save=True, waste=True, none=False)
    row = bot(0.4)[0]
    assert row[9] == 1 and row[5] == 0, "the healing slot, and no swing with a potion in hand"


def test_the_off_hand_potion_goes_first_with_the_sword_in_hand():
    row = ScriptedOpponent(("combo",)).actions(_with_potions(0.4, 2.5, 1.3, off_hand=12))[0]
    assert row[7] == 1 and row[9] == 0 and row[5] == 0


def test_a_healer_looks_down_first_and_the_runner_turns_away():
    rows = ScriptedOpponent(("combo",), potions=("rush", "run")).actions(_with_potions(0.4, 2.5, n=2))
    assert (rows[:, 3] > 0).all() and not rows[:, 7].any() and not rows[:, 9].any(), "keeps the sword while looking down"
    assert abs(rows[1, 2]) > 0.1 and rows[1, 1] == 1 and rows[1, 6] == 1


def test_an_empty_slot_is_refilled_out_of_reach():
    bar = features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    obs = _with_potions(1.0, 8.0)
    bot = ScriptedOpponent(("combo",))
    assert bot.actions(obs)[0, 9] == 0
    obs[:, bar + 3] = 0.0
    assert bot.actions(obs)[0, 9] == 3, "takes the empty slot"
    obs[:, features.SELF_SLOT] = 3 / 8
    assert bot.actions(obs)[0, 9] == features.HOTBAR_SLOTS + features.SPLASH_HEALING


def test_without_potions_nothing_changes():
    obs = _obs_with_enemy(0.3, 0.0, 2.5, n=5)
    obs[:, 0] = 0.1
    rows = [ScriptedOpponent(("combo",), potions=(h,)).actions(obs) for h in POTION_HABITS]
    assert all((r == rows[-1]).all() for r in rows)


def _renewing(pitch=0.0, slot=0, held=None, left=(3, 3, 3), distance=2.0, hp=1.0, missing=(16, 15, 33)):
    """One row from `_renew_effects`, with `held` in the selected slot."""
    bar = features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    obs = _with_potions(hp, distance, pitch)
    obs[:, features.SELF_SLOT] = slot / 8
    if held is not None:
        obs[:, bar + slot] = held / 16
    for item, count in zip((16, 15, 33), left):
        obs[:, features.inventory_offset() + item - 1] = count / 16
    for item in missing:
        obs[:, features.effects_offset() + features.SPLASH_EFFECTS[item]] = 0.0
    return ScriptedOpponent(("combo",)).actions(obs)[0]


def test_all_effects_are_renewed_in_one_go_next_to_the_enemy():
    key = features.HOTBAR_SLOTS
    assert _renewing()[[5, 7, 9]].tolist() == [0, 0, 8], "a slot without the sword first"
    assert _renewing(slot=8)[9] == key + 16, "then strength into it"
    row = _renewing(slot=8, held=16)
    assert row[3] > 0 and row[[5, 7, 9]].tolist() == [0, 0, 8], "holds it while looking down, without swinging"
    assert _renewing(1.3, 8, 16)[[7, 9]].tolist() == [1, 8]
    # Strength is on its way down, which isn't visible, but there is one less of it.
    assert _renewing(1.3, 8, 0, (2, 3, 3))[[7, 9]].tolist() == [0, key + 15]
    assert _renewing(1.3, 8, 0, (2, 2, 3))[[7, 9]].tolist() == [0, key + 33]
    assert _renewing(1.3, 8, 0, (2, 2, 2))[[7, 9]].tolist() == [0, 0], "no second round while the last one falls"
    assert _renewing(1.3, 8, 0, (1, 0, 1))[[7, 9]].tolist() == [0, 0], "nor when another kind ran out"
    assert _renewing(slot=8, held=0, left=(0, 0, 0))[9] == 0, "none left: back to the sword"


def test_waiting_for_a_blocked_hotkey_keeps_asking_for_the_same_potion():
    rows = [_renewing(pitch, 8, 0, (2, 3, 3), distance) for pitch in (0.9, 1.3) for distance in (1.0, 3.9, 4.1, 9.0)]
    assert {r[9] for r in rows} == {features.HOTBAR_SLOTS + 15} and not any(r[5] for r in rows)


def test_healing_goes_before_renewing_unless_the_potion_is_in_hand():
    assert _renewing(hp=0.3)[9] != 8
    assert _renewing(1.3, 8, 16, hp=0.3)[[7, 9]].tolist() == [1, 8]
