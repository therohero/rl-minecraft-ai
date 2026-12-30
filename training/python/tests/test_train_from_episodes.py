"""Tests for `train_from_episodes._load_session` - the trailing outcome
record the mod now logs (`{t, outcome, self_hp_end, enemy_hp_end}`) must
drive the terminal reward, and fights recorded with another observation version
must be skipped."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import train_from_episodes as tfe

_ARGS = SimpleNamespace(turn_penalty=0.0, turn_jerk_penalty=0.0, aim_error_penalty=0.0,
                        per_hp_dealt=1.0, per_hp_taken=1.0, win=100.0, loss=100.0,
                        approach_per_block=0.0, aim_bonus=0.0)


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    # _load_session only needs a stable feature-vector length here.
    monkeypatch.setattr(tfe.features, "observation_to_row",
                        lambda o: np.zeros(4, dtype=np.float32))
    monkeypatch.setattr(tfe, "ARGS", _ARGS, raising=False)


def _tick(t, self_hp, enemy_hp, present=True):
    enemies = [{"present": 1.0 if present else 0.0, "hp": enemy_hp}]
    return {"t": t, "kit": "sword", "target": "foe",
            "obs": {"self_hp": self_hp, "enemies": enemies}, "action": {}}


def _write(tmp_path, ticks, outcome_rec=None):
    p = tmp_path / "session-test.jsonl"
    with p.open("w") as f:
        for r in ticks:
            f.write(json.dumps(r) + "\n")
        rec = {"t": len(ticks), "outcome": "unknown", "wire_version": tfe.features.WIRE_VERSION}
        f.write(json.dumps({**rec, **(outcome_rec or {})}) + "\n")
    return str(p)


def test_explicit_win_outcome_applies_bonus(tmp_path):
    # enemy stays "present" the whole time -> the legacy heuristic would NOT
    # award a win, so a positive terminal reward proves the record won.
    ticks = [_tick(i, 20.0, 20.0) for i in range(5)]
    path = _write(tmp_path, ticks, {"t": 5, "outcome": "win",
                                    "self_hp_end": 20.0, "enemy_hp_end": 0.0})
    _, _, _, _, reward, done = tfe._load_session(path, scale=10.0)
    assert done[-1] == 1.0
    assert reward[-1] == pytest.approx(_ARGS.win + 20.0)  # bonus + final-tick kill


def test_explicit_loss_outcome_applies_penalty(tmp_path):
    ticks = [_tick(i, 20.0, 20.0) for i in range(5)]
    path = _write(tmp_path, ticks, {"t": 5, "outcome": "loss",
                                    "self_hp_end": 0.0, "enemy_hp_end": 20.0})
    _, _, _, _, reward, _ = tfe._load_session(path, scale=10.0)
    assert reward[-1] == pytest.approx(-_ARGS.loss - 20.0)  # penalty + final-tick damage taken


def test_unknown_outcome_no_terminal_bonus(tmp_path):
    ticks = [_tick(i, 20.0, 20.0) for i in range(5)]
    path = _write(tmp_path, ticks, {"t": 5, "outcome": "unknown",
                                    "self_hp_end": 20.0, "enemy_hp_end": 20.0})
    _, _, _, _, reward, _ = tfe._load_session(path, scale=10.0)
    assert reward[-1] == pytest.approx(0.0)


def test_find_sessions_skips_manifest(tmp_path):
    (tmp_path / "sword").mkdir()
    (tmp_path / "sword" / "session-a.jsonl").write_text('{"t":0}\n')
    (tmp_path / "manifest.jsonl").write_text(
        '{"session":"session-a.jsonl","kit":"sword","outcome":"win"}\n' * 5)
    found = tfe._find_sessions(str(tmp_path))
    assert [p.rsplit("/", 1)[-1] for p in found] == ["session-a.jsonl"]


@pytest.mark.parametrize("rec", [None, {"t": 5, "outcome": "win"}, {"t": 5, "outcome": "win", "wire_version": 9}])
def test_other_observation_versions_are_skipped(tmp_path, rec):
    ticks = [_tick(i, 20.0, 20.0) for i in range(5)]
    path = tmp_path / "session-old.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [*ticks, *([rec] if rec else [])]))
    assert tfe._load_session(str(path), scale=10.0) is None


def test_approach_shaping_rewards_closing_distance(tmp_path, monkeypatch):
    monkeypatch.setattr(tfe, "ARGS", SimpleNamespace(**{**vars(_ARGS), "approach_per_block": 0.1}))
    def tick(t, dist):
        enemies = [{"present": 1.0, "hp": 20.0, "rel_x": 0.0, "rel_y": 0.0, "rel_z": dist}]
        return {"t": t, "kit": "sword", "target": "foe",
                "obs": {"self_hp": 20.0, "enemies": enemies}, "action": {}}
    path = _write(tmp_path, [tick(0, 6.0), tick(1, 5.0), tick(2, 4.0), tick(3, 4.0)])
    reward = tfe._load_session(path, 1.0)[4]
    np.testing.assert_allclose(reward[:3], [0.1, 0.1, 0.0], atol=1e-6)


def test_aim_shaping_prefers_facing_the_enemy():
    args = SimpleNamespace(**{**vars(_ARGS), "aim_bonus": 1.0})
    tfe.ARGS = args
    ahead = {"self_pitch": 0.0}
    e_front = {"rel_x": 0.0, "rel_y": 0.72, "rel_z": 5.0}  # eye-level target dead ahead
    e_side = {"rel_x": 5.0, "rel_y": 0.72, "rel_z": 0.0}
    assert tfe._potential(ahead, e_front, True) == pytest.approx(1.0, abs=1e-6)
    assert tfe._potential(ahead, e_side, True) == pytest.approx(0.0, abs=1e-6)
    assert tfe._potential(ahead, e_front, False) == 0.0


def test_looking_at_the_sky_does_not_help_with_an_enemy_behind():
    behind, ahead = {"rel_x": 0.0, "rel_y": 0.0, "rel_z": -3.0}, {"rel_x": 0.0, "rel_y": 0.0, "rel_z": 3.0}
    assert tfe._aim_error({"self_pitch": 0.0}, ahead) < 0.1
    assert tfe._aim_error({"self_pitch": 0.0}, behind) > 0.95
    assert tfe._aim_error({"self_pitch": -1.4}, behind) > 0.95
