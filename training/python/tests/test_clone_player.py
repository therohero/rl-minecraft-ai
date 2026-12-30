"""Copying a person from recorded fights."""

import math

import numpy as np
import torch

import clone_player as cp
import features


def _line(tick, name, x, z, yaw, keys, y=0.0, ground=1, hp=20.0, mode="SURVIVAL"):
    return f"T,{tick},{name},{x:.3f},{y:.3f},{z:.3f},{yaw:.3f},0.000,{ground},{hp:.3f},0.000,1,{keys},{mode},DIAMOND_SWORD,1.000,5,,20"


def _write(tmp_path, lines):
    path = tmp_path / "fight.csv"
    path.write_text("# header\n" + "\n".join(lines) + "\n")
    return str(path)


def test_the_enemy_ahead_is_ahead_at_every_yaw(tmp_path):
    e = cp.enemy0_offset()
    for yaw in (0.0, 90.0, 200.0):
        fx, fz = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
        lines = []
        for t in range(4):
            lines += [_line(t, "Me", 0.1 * t * fx, 0.1 * t * fz, yaw, "Wr"), _line(t, "Bot", 3 * fx, 3 * fz, 0, "")]
        obs, _ = cp.samples(_write(tmp_path, lines), "Me")
        np.testing.assert_allclose(obs[0, [e, e + 2, e + 4]], [1, 0, 2.9], atol=2e-3)
        np.testing.assert_allclose(obs[0, 1:4], [0, 0, 0.1 * cp.GROUND_DRAG], atol=2e-3)  # moving forward


def test_an_action_is_what_the_player_did_next(tmp_path):
    lines = []
    for t, (yaw, keys) in enumerate([(170, "W"), (175, "W"), (-178, "ASjn"), (-178, "Dr")]):
        lines += [_line(t, "Me", 0, 0, yaw, keys), _line(t, "Bot", 0, 3, 0, "")]
    lines += ["S,2,Me", "S,3,Bot", "H,1,Bot,Me,0.8,0,ENTITY_ATTACK"]
    obs, actions = cp.samples(_write(tmp_path, lines), "Me")
    # move_x, move_z, yaw, pitch, jump, attack, sprint, use, sneak; the turn wraps around 180 degrees
    np.testing.assert_allclose(actions[0], [-1, -1, math.radians(7), 0, 1, 1, 0, 0, 1], atol=1e-5)
    np.testing.assert_allclose(actions[1], [1, 0, 0, 0, 0, 0, 1, 0, 0], atol=1e-5)
    np.testing.assert_allclose(obs[:, 16], [1.0, 0.95])  # hurt since tick 1


def test_respawns_creative_and_the_dead_are_left_out(tmp_path):
    def usable(second):
        lines = []
        for t in range(3):
            lines += [second if t == 1 else _line(t, "Me", 0, 0, 0, ""), _line(t, "Bot", 0, 3, 0, "")]
        return len(cp.samples(_write(tmp_path, lines), "Me")[0])

    assert usable(_line(1, "Me", 0, 0, 0, "")) == 1
    assert usable(_line(1, "Me", 9, 0, 0, "")) == 0
    assert usable(_line(1, "Me", 0, 0, 0, "", mode="CREATIVE")) == 0
    assert usable(_line(1, "Me", 0, 0, 0, "", hp=0.0)) == 0


def test_the_copy_presses_and_turns_like_the_player():
    """Someone who turns to the enemy, holds W when far, strafes left when near."""
    rng = np.random.default_rng(0)
    n, e = 4000, cp.enemy0_offset()
    obs = np.zeros((n, features.OBS_DIM), dtype=np.float32)
    obs[:, e] = 1.0
    angle, dist = rng.uniform(-1, 1, n), rng.uniform(1, 6, n)
    obs[:, e + 2], obs[:, e + 4] = -np.sin(angle) * dist, np.cos(angle) * dist
    actions = np.zeros((n, 9), dtype=np.float32)
    far = dist > 3
    actions[:, 1], actions[:, 2] = far, np.clip(angle * 0.3, -0.15, 0.15)
    actions[:, 5] = ~far
    model, _ = cp.train_clone(obs, actions, epochs=15)

    x = torch.as_tensor(obs)
    x[:, -20:] = 5.0  # terrain the recording never showed must not matter
    out = model.act(x)
    key = np.where(out["squashed_cont"][:, :2].abs() > cp.KEY_THRESHOLD, out["squashed_cont"][:, :2].sign(), 0)
    clear = np.abs(dist - 3) > 0.3
    assert np.mean(key[clear, 1] == far[clear]) > 0.9
    assert np.mean(out["binary_action"][:, 1].numpy()[clear] == ~far[clear]) > 0.9
    turn = out["squashed_cont"][:, 2].numpy() * features.active_constants().max_look_delta
    assert np.corrcoef(turn, actions[:, 2])[0, 1] > 0.9
    assert (out["slot_action"] == 0).all()
