"""Tests for `teach_potions.py`: what the teacher does, and that a copy learns it."""

import numpy as np
import torch

import features
from opponents import potion_lesson
from ppo_agent import ActorCritic
from teach_potions import HOTKEY_GAP, ONE, HotkeyLimit, SpentPotions, copy_loss, due_by_step, slip, teacher_actions, with_effects, without_potions


def _situations():
    """Healthy, hurt, hurt and looking down, and healthy with the potion still in hand."""
    bar = features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    enemy = features.others_offset()
    obs = torch.zeros(4, features.OBS_DIM)
    obs[:, 7] = 1.0  # cos(pitch): looking straight ahead
    obs[:, [bar, bar + 1]] = torch.tensor([1 / 16, 12 / 16])
    obs[:, features.inventory_offset() + features.SPLASH_HEALING - 1] = 1.0
    obs[:, enemy], obs[:, enemy + 4] = 1.0, 2.0
    obs[:, 0] = torch.tensor([1.0, 0.3, 0.3, 1.0])
    obs[2, 6], obs[2, 7] = np.sin(1.3), np.cos(1.3)
    obs[3, features.SELF_SLOT] = 1 / 8
    return obs


def test_the_copy_learns_to_look_down_throw_and_take_the_sword_again():
    torch.manual_seed(0)
    fighter = ActorCritic(obs_dim=features.OBS_DIM, hidden_size=32, num_layers=1)
    obs = _situations()
    lesson = torch.from_numpy(potion_lesson(obs.numpy()))
    assert lesson[:, 0].tolist() == lesson[:, 1].tolist() == [0, 1, 1, 0]

    student = ActorCritic(obs_dim=features.OBS_DIM, hidden_size=32, num_layers=1)
    goal = teacher_actions(fighter, obs, lesson)
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    for _ in range(400):
        opt.zero_grad()
        copy_loss(student(obs), *goal).backward()
        opt.step()
    mean, _, buttons, slots, *_ = student(obs)
    assert slots.argmax(-1).tolist() == [0, 0, 1, 0]
    assert (buttons[:, 3] > 0).tolist() == [False, False, True, False]
    assert torch.tanh(mean[1, 3]) > 0.8, "looks down"
    fights = fighter(without_potions(obs))[0]
    assert torch.allclose(mean[[0, 3]], fights[[0, 3]], atol=0.1), "fights like before"


def test_without_potions_the_teacher_only_fights():
    fighter = ActorCritic(obs_dim=features.OBS_DIM, hidden_size=16, num_layers=1)
    obs = _situations()
    obs[:, features.inventory_offset() : features.inventory_offset() + features.OBS_INVENTORY_FLOATS + features.HOTBAR_SLOTS] = 0.0
    lesson = torch.from_numpy(potion_lesson(obs.numpy()))
    mean, chance, slot = teacher_actions(fighter, obs, lesson)
    assert not lesson[:, :2].any() and (slot.argmax(-1) == 0).all() and not chance[:, 3].any()
    assert torch.allclose(mean, fighter(without_potions(obs))[0].clamp(-2, 2))


def test_a_policy_that_heals_keeps_its_own_way_and_only_learns_to_renew_effects():
    fighter = ActorCritic(obs_dim=features.OBS_DIM, hidden_size=16, num_layers=1)
    obs = _situations()
    obs[:, [features.inventory_offset() + item - 1 for item in (15, 16, 33)]] = 3 / 16
    effects = [features.effects_offset() + e for e in (0, 2, 4)]
    obs[:, effects] = torch.tensor([0.5, 0.5, 0.25])
    obs[0, effects[1]] = 0.0  # strength ran out, and the enemy is far away
    obs[0, features.others_offset() + 4] = 8.0
    lesson = torch.from_numpy(potion_lesson(obs.numpy(), heal=False))
    assert lesson[:, 0].tolist() == [1, 0, 0, 0], "being hurt is left to the policy"
    _, chance, slot = teacher_actions(fighter, obs, lesson, effects_only=True)
    _, _, buttons, slots, *_ = fighter(obs)
    assert slot[0].argmax() == 2 and slot[0].max() == 1, "fetches it to the first empty slot"
    assert torch.allclose(slot[1:], torch.softmax(slots, -1)[1:])
    assert torch.allclose(chance[1:, 3], torch.sigmoid(buttons)[1:, 3])


def test_a_sword_that_left_the_hotbar_is_fetched_back_to_the_first_slot():
    obs = _situations()
    bar = features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    obs[:, features.inventory_offset() + features.SWORD - 1] = 1 / 16
    obs[1:, bar] = 0.0  # lost in all but the first
    obs[2, features.OFF_HAND] = 1 / 16
    lesson = potion_lesson(obs.numpy())
    assert lesson[1:, 0].all() and lesson[0, 0] == 0
    fetch, swap_hands = features.HOTBAR_SLOTS + features.SWORD, features.HOTBAR_ACTION_DIM - 1
    assert lesson[1:, 2].tolist() == [fetch, swap_hands, 0], "the last one still has to select the slot"
    assert not lesson[1:, 1].any() and not lesson[1:, 3].any(), "no throw without the sword"


def test_slips_only_happen_with_the_sword_in_hand():
    obs = _situations().numpy().repeat(20000, 0)
    actions = np.zeros((len(obs), features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
    slip(obs, actions, np.random.default_rng(1))
    slipped = actions[:, 9].reshape(4, -1) >= features.HOTBAR_SLOTS
    assert 15 < slipped[0].sum() < 60 and not slipped[3].any()


def test_most_tries_to_fetch_a_lost_sword_fail_while_teaching():
    obs = _situations().numpy()[:1].repeat(6000, 0)
    obs[:, features.inventory_offset() + features.SWORD - 1] = 1 / 16
    obs[:, features.inventory_offset() + features.OBS_INVENTORY_FLOATS] = 0.0
    actions = np.zeros((len(obs), features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
    actions[:, 9] = fetch = features.HOTBAR_SLOTS + features.SWORD
    slip(obs, actions, np.random.default_rng(1))
    assert 100 < (actions[:, 9] == fetch).sum() < 320


def test_a_second_hotkey_has_to_wait_like_live():
    obs = np.zeros((2, features.obs_dim()), dtype=np.float32)
    obs[:, features.SELF_SLOT] = 1.0
    limit, done = HotkeyLimit(2), []
    for _ in range(HOTKEY_GAP + 1):
        actions = np.zeros((2, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
        actions[0, 9], actions[1, 9] = features.HOTBAR_SLOTS + 16, 3
        limit.apply(obs, actions)
        done.append(actions[0, 9])
        assert actions[1, 9] == 3, "number keys are free"
    assert done == [features.HOTBAR_SLOTS + 16] + [8] * (HOTKEY_GAP - 1) + [features.HOTBAR_SLOTS + 16]


def test_every_step_of_a_lesson_is_practised_equally():
    lessons = torch.zeros(6, 5)
    lessons[1:, 0] = 1.0
    lessons[1:, 2] = torch.tensor([0.0, 3.0, 8.0, 24.0, 24.0])
    assert [g.tolist() for g in due_by_step(lessons)] == [[1], [2, 3], [4, 5]]
    assert due_by_step(torch.zeros(2, 5)) == []


def test_spent_potions_are_gone_for_the_whole_match():
    at = [features.inventory_offset() + item - 1 for item in (16, 15, 33)]
    obs = np.zeros((400, features.OBS_DIM), dtype=np.float32)
    obs[:, at] = 3 * ONE
    obs[:, features.inventory_offset() + features.OBS_INVENTORY_FLOATS + 8] = ONE * 16  # strength in the last slot
    spent = SpentPotions(len(obs), np.random.default_rng(0))
    left = np.rint(spent.hide(obs)[:, at] / ONE).astype(int)
    assert set(left[:, 1]) == {0, 1, 2, 3} and set(left[:, 0]) == {1, 2, 3}, "what is on the hotbar stays"
    assert 0.4 < (left == 3).all(1).mean() < 0.7
    assert 0.15 < (left[:, 1:] == 0).all(1).mean() < 0.3, "all of them gone is common enough to learn"
    spent.restart(np.zeros(len(obs), dtype=bool))
    assert (np.rint(spent.hide(obs)[:, at] / ONE) == left).all() and (obs[:, at] == 3 * ONE).all()


def test_a_hotkey_for_a_spent_potion_does_nothing():
    strength, healing = features.HOTBAR_SLOTS + 16, features.HOTBAR_SLOTS + features.SPLASH_HEALING
    seen = np.zeros((3, features.OBS_DIM), dtype=np.float32)
    seen[:, features.SELF_SLOT] = 4 / 8
    seen[1, features.inventory_offset() + 16 - 1] = ONE
    actions = np.zeros((3, features.ACTION_FLOATS_PER_SLOT), dtype=np.float32)
    actions[:, 9] = [strength, strength, healing]
    SpentPotions(3, np.random.default_rng(0)).withhold(seen, actions)
    assert actions[:, 9].tolist() == [4, strength, healing], "the selected slot, when there is none"


def test_the_fighter_always_sees_its_effects_running():
    obs = _situations()
    seen = with_effects(obs)
    assert seen[:, [features.effects_offset() + e for e in (2, 0, 4)]].tolist() == [[0.5, 0.5, 0.25]] * 4
    assert (obs[:, features.effects_offset() + 2] == 0).all()
