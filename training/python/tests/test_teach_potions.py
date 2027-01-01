"""Tests for `teach_potions.py`: what the teacher does, and that a copy learns it."""

import numpy as np
import torch

import features
from opponents import potion_lesson
from ppo_agent import ActorCritic
from teach_potions import copy_loss, slip, teacher_actions, without_potions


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
    obs[:, effects] = 0.5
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
