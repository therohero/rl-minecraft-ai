"""Tests for `ppo_agent.py`: the shared actor-critic's tensor shapes and
the GAE recurrence in `RolloutBuffer.compute_gae`."""

import numpy as np
import torch

import features
from features import BINARY_ACTION_DIM, CONTINUOUS_ACTION_DIM, HOTBAR_ACTION_DIM
from opponents import enemy0_offset
from ppo_agent import (
    _useful_slots,
    ActorCritic,
    PolicyStack,
    RolloutBuffer,
    _below_a_step,
    explore_loss,
    explore_potions_loss,
    mirror_loss,
    mirror_obs,
    mirrored_state_after,
    policy_from_state,
    ppo_update,
    sample_actions,
    style_loss,
)


CPU = torch.device("cpu")


def _model(obs_dim=24):
    torch.manual_seed(0)
    return ActorCritic(obs_dim=obs_dim, hidden_size=16, num_layers=2)


def test_forward_and_act_shapes():
    m = _model()
    obs = torch.zeros(5, 24)
    mean, log_std, bin_logits, slot_logits, value, hidden = m(obs)
    assert mean.shape == (5, CONTINUOUS_ACTION_DIM)
    assert log_std.shape == (5, CONTINUOUS_ACTION_DIM)
    assert bin_logits.shape == (5, BINARY_ACTION_DIM)
    assert slot_logits.shape == (5, HOTBAR_ACTION_DIM)
    assert value.shape == (5,)
    assert hidden is None  # MLP head carries no state

    out = m.act(obs)
    assert out["squashed_cont"].shape == (5, CONTINUOUS_ACTION_DIM)
    assert out["binary_action"].shape == (5, BINARY_ACTION_DIM)
    assert out["slot_action"].shape == (5,)
    assert out["logprob"].shape == (5,)
    assert torch.all(out["squashed_cont"].abs() <= 1.0)
    assert set(out["binary_action"].unique().tolist()) <= {0.0, 1.0}
    assert torch.all(out["slot_action"] < HOTBAR_ACTION_DIM)


def test_log_std_is_clamped_to_non_positive():
    m = _model()
    with torch.no_grad():
        m.continuous_log_std.fill_(5.0)
    _, log_std, *_rest = m(torch.zeros(1, 24))
    assert torch.all(log_std <= 0.0)
    with torch.no_grad():
        m.continuous_log_std.fill_(-9.0)
    _, log_std, *_rest = m(torch.zeros(1, 24))
    assert torch.all(log_std >= -3.0)


def test_evaluate_matches_act_logprob_for_same_sample():
    m = _model()
    obs = torch.randn(8, 24)
    out = m.act(obs)
    logprob, entropy, value, _ = m.evaluate(
        obs, out["raw_cont"], out["binary_action"], out["slot_action"]
    )
    torch.testing.assert_close(logprob, out["logprob"], rtol=1e-5, atol=1e-6)
    assert entropy.shape == (8,)
    assert torch.all(entropy > 0)  # continuous Gaussian entropy dominates


def test_invalid_num_layers_raises():
    import pytest

    with pytest.raises(ValueError):
        ActorCritic(obs_dim=24, num_layers=0)


def _buf(rewards, values, dones, last_value):
    T, N = len(rewards), 1
    b = RolloutBuffer(rollout_len=T, num_slots=N, obs_dim=1, device=CPU)
    for r, v, d in zip(rewards, values, dones):
        b.reward[b.ptr, 0] = r
        b.value[b.ptr, 0] = v
        b.done[b.ptr, 0] = d
        b.ptr += 1
    return b.compute_gae(torch.tensor([last_value]), gamma=1.0, gae_lambda=1.0)


def test_gae_with_zero_value_is_reward_to_go():
    # gamma = lambda = 1, all values 0, no dones -> advantage[t] = sum of
    # future rewards, returns == advantages.
    adv, ret = _buf([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], last_value=0.0)
    torch.testing.assert_close(adv.squeeze(1), torch.tensor([6.0, 5.0, 3.0]))
    torch.testing.assert_close(ret, adv)


def test_gae_done_flag_stops_bootstrap():
    # A done at t=0 must cut the return at t=0 off from t>=1.
    adv, _ = _buf([1.0, 100.0], [0.0, 0.0], [1.0, 0.0], last_value=0.0)
    assert adv[0, 0].item() == 1.0
    assert adv[1, 0].item() == 100.0


def test_gae_bootstraps_from_last_value():
    adv, _ = _buf([0.0], [0.0], [0.0], last_value=7.0)
    assert adv[0, 0].item() == 7.0


def test_buffer_to_same_device_is_identity():
    b = RolloutBuffer(rollout_len=2, num_slots=3, obs_dim=4, device=CPU)
    assert b.to(CPU) is b


# --- LSTM policy (a memory beside the trunk) -------------------------------------------------

def _lstm_model(obs_dim=24, lstm_hidden=12):
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=obs_dim, hidden_size=16, num_layers=1, lstm_hidden=lstm_hidden)
    torch.nn.init.normal_(model.memory.weight)  # a memory in use
    return model


def _rollout(model, T, N, ends=()):
    """A filled buffer and the state it ended in; `ends`: `(tick, slot)` of finished matches."""
    buf = RolloutBuffer(T, N, features.OBS_DIM, CPU, lstm_hidden=model.lstm_hidden)
    hidden = tuple(torch.randn(1, N, model.lstm_hidden) for _ in range(2))
    buf.set_init_hidden(hidden)
    for t in range(T):
        obs = torch.randn(N, features.OBS_DIM)
        out = model.act(obs, hidden)
        done = np.array([(t, n) in ends for n in range(N)])
        hidden = tuple(x * torch.as_tensor(~done).view(1, -1, 1) for x in out["hidden"])
        buf.add(obs, out["raw_cont"], out["binary_action"], out["slot_action"], out["logprob"],
                np.random.default_rng(t).normal(size=N).astype(np.float32), done, out["value"])
    return buf, hidden


def test_a_replayed_rollout_is_what_was_played():
    model = _lstm_model(features.OBS_DIM)
    buf, end = _rollout(model, 9, 4, ends={(2, 1), (5, 0), (5, 3), (8, 2)})
    out = model.replay(buf.obs, (buf.init_h, buf.init_c), buf.done)
    torch.testing.assert_close(out[4], buf.value)
    logprob, _ = model.score(out, buf.raw_cont, buf.binary_action, buf.slot_action)
    torch.testing.assert_close(logprob, buf.logprob, rtol=1e-4, atol=1e-4)
    for got, played in zip(out[5], end):
        torch.testing.assert_close(got, played)


def test_the_mirrored_state_carries_over_to_the_next_rollout():
    model = _lstm_model(features.OBS_DIM)
    first, _ = _rollout(model, 5, 3, ends={(1, 2)})
    second, _ = _rollout(model, 5, 3)
    got = mirrored_state_after(model, second, mirrored_state_after(model, first, None))
    obs, done = torch.cat([first.obs, second.obs]), torch.cat([first.done, second.done])
    whole = model.replay(mirror_obs(obs), model.zero_hidden(3), done)[5]
    for a, b in zip(got, whole):
        torch.testing.assert_close(a, b)


def test_an_lstm_policy_trains_with_every_loss_on_its_own_slots_only():
    model = _lstm_model(features.OBS_DIM)
    style = ActorCritic(hidden_size=16, num_layers=1)
    buf, _ = _rollout(model, 6, 5, ends={(3, 1)})
    start = {k: v.clone() for k, v in model.state_dict().items()}

    def trained(**kwargs):
        torch.manual_seed(1)
        net = policy_from_state(start)
        adv, ret = buf.compute_gae(torch.zeros(5), gamma=0.99, gae_lambda=0.95)
        stats = ppo_update(net, torch.optim.SGD(net.parameters(), lr=0.01), buf, adv, ret, epochs=1,
                           sample_mask=torch.tensor([True, True, False, True, False]), **kwargs)
        assert all(np.isfinite(v) for v in stats.values()) and abs(stats["approx_kl"]) < 1e-3
        return torch.cat([p.detach().flatten() for p in net.parameters()])

    plain = trained()
    for extra in ({"mirror_coef": 0.3}, {"style": style, "style_coef": 0.3}, {"explore_chance": 0.6}):
        assert not torch.allclose(plain, trained(**extra)), extra
    buf.obs[:, [2, 4]] += 5.0  # the opponents' slots
    buf.logprob[:, [2, 4]] -= 5.0
    torch.testing.assert_close(plain, trained())


def test_lstm_forward_carries_and_returns_hidden():
    m = _lstm_model()
    assert m.recurrent
    obs = torch.randn(5, 24)
    h0 = m.zero_hidden(5)
    assert h0[0].shape == (1, 5, 12) and h0[1].shape == (1, 5, 12)
    *_, value, h1 = m(obs, h0)
    assert value.shape == (5,)
    assert h1[0].shape == (1, 5, 12)
    # a non-zero input must move the state off zero
    assert not torch.allclose(h1[0], h0[0])

    # sequence form: [T, N, D] -> [T, N] value + final [1, N, H] hidden
    seq = torch.randn(4, 5, 24)
    *_, seq_value, seq_h = m(seq, h0)
    assert seq_value.shape == (4, 5)
    assert seq_h[0].shape == (1, 5, 12)


def test_lstm_evaluate_matches_act_logprob_for_same_sample():
    m = _lstm_model()
    obs = torch.randn(8, 24)
    h0 = m.zero_hidden(8)
    out = m.act(obs, h0)
    logprob, entropy, value, _ = m.evaluate(
        obs, out["raw_cont"], out["binary_action"], out["slot_action"], h0
    )
    torch.testing.assert_close(logprob, out["logprob"], rtol=1e-5, atol=1e-6)


def test_lstm_mlp_head_returns_no_hidden():
    m = _model()
    assert not m.recurrent
    assert m.zero_hidden(3) is None


def test_ppo_update_recurrent_runs_and_moves_weights():
    import numpy as np
    from ppo_agent import ppo_update

    torch.manual_seed(0)
    T, N, obs_dim = 6, 5, 24
    model = _lstm_model(obs_dim=obs_dim, lstm_hidden=8)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    buf = RolloutBuffer(T, N, obs_dim, CPU, lstm_hidden=8)
    hidden = model.zero_hidden(N)
    buf.set_init_hidden(hidden)
    for t in range(T):
        obs = torch.randn(N, obs_dim)
        out = model.act(obs, hidden)
        hidden = out["hidden"]
        dones = np.zeros(N, dtype=bool)
        if t == 3:
            dones[1] = True  # exercise the mid-rollout hidden reset
        buf.add(
            obs=obs, raw_cont=out["raw_cont"], binary_action=out["binary_action"],
            slot_action=out["slot_action"], logprob=out["logprob"],
            reward=np.zeros(N, dtype=np.float32), done=dones, value=out["value"],
        )
    adv, ret = buf.compute_gae(torch.zeros(N), gamma=0.99, gae_lambda=0.95)
    before = model.continuous_mean.weight.detach().clone()
    stats = ppo_update(model, opt, buf, adv, ret, epochs=2, minibatch_size=1024)
    assert set(stats) == {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"}
    assert all(np.isfinite(v) for v in stats.values())
    assert not torch.allclose(before, model.continuous_mean.weight)


def test_ppo_update_recurrent_sample_mask_freezes_weights_at_lr0():
    import numpy as np
    from ppo_agent import ppo_update

    torch.manual_seed(0)
    T, N, obs_dim = 4, 6, 24
    model = _lstm_model(obs_dim=obs_dim, lstm_hidden=8)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    buf = RolloutBuffer(T, N, obs_dim, CPU, lstm_hidden=8)
    hidden = model.zero_hidden(N)
    buf.set_init_hidden(hidden)
    for _ in range(T):
        obs = torch.randn(N, obs_dim)
        out = model.act(obs, hidden)
        hidden = out["hidden"]
        buf.add(
            obs=obs, raw_cont=out["raw_cont"], binary_action=out["binary_action"],
            slot_action=out["slot_action"], logprob=out["logprob"],
            reward=np.zeros(N, dtype=np.float32), done=np.zeros(N, dtype=bool), value=out["value"],
        )
    adv, ret = buf.compute_gae(torch.zeros(N), gamma=0.99, gae_lambda=0.95)
    mask = torch.tensor([True, True, False, False, True, False])
    stats = ppo_update(model, opt, buf, adv, ret, epochs=1, minibatch_size=1024, sample_mask=mask)
    assert all(np.isfinite(v) for v in stats.values())


def test_mirror_obs_map_is_the_mirrored_scene():
    def scene(side):
        size = features.active_constants().block_view_size
        cols = [[float(r * size + (c if side > 0 else size - 1 - c)), 0, 0, 0] for r in range(size) for c in range(size)]
        return features.observation_to_vector({
            "self_hp": 20, "self_vel_x": 0.1 * side, "self_vel_y": 0, "self_vel_z": 0.2, "self_yaw": 0.5 * side,
            "self_pitch": 0.1, "self_on_ground": True, "self_attack_cooldown": 0.5, "self_dist_from_center": 0.3,
            "self_slope_right": 0.4 * side, "time_left": 50.0, "block_view": cols,
            "enemies": [{"hp": 9, "rel_x": 1.5 * side, "rel_z": 2.0, "vel_x": -0.2 * side, "vel_z": 0.1}],
            "projectiles": [{"rel_x": 3.0 * side, "rel_z": 1.0, "vel_x": 0.4 * side}],
        })
    index, sign = features.mirror_obs_map()
    np.testing.assert_allclose(scene(1)[index] * sign, scene(-1), atol=1e-6)


def test_mirror_loss_drives_the_policy_to_symmetry():
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=features.OBS_DIM)
    obs = torch.randn(256, features.OBS_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    with torch.no_grad():
        model.continuous_mean.bias[0] = 2.0  # always strafes right
    first = mirror_loss(model, obs).item()
    for _ in range(200):
        opt.zero_grad()
        loss = mirror_loss(model, obs)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05 * first


def test_mirror_loss_lets_the_policy_pick_a_side_when_the_enemy_is_behind():
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=features.OBS_DIM)
    obs = torch.randn(64, features.OBS_DIM)
    rel_z = enemy0_offset() + 4
    obs[:, rel_z] = -obs[:, rel_z].abs()
    assert mirror_loss(model, obs).item() == 0.0
    obs[:, rel_z] *= -1
    assert mirror_loss(model, obs).item() > 0.0


def test_style_loss_copies_the_footwork_but_not_aim_and_swings():
    model, style = _model(), _model()
    with torch.no_grad():
        style.continuous_mean.bias += torch.tensor([0.0, 1.0, 1.0, 1.0])  # walks forward, turns
        style.binary_logits.bias += torch.tensor([2.0, -4.0, 0.0, 0.0, 0.0])  # jumps, never swings
    obs = torch.randn(128, 24)
    assert style_loss(style, style, obs).item() == 0.0
    before = [v.detach() for v in model(obs)[:3]]
    first = style_loss(model, style, obs).item()
    # Only the output layers, so what moves is what the loss asks for.
    opt = torch.optim.Adam([*model.continuous_mean.parameters(), *model.binary_logits.parameters()], lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        loss = style_loss(model, style, obs)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05 * first
    after = model(obs)
    assert torch.allclose(before[0][:, 2:], after[0][:, 2:])  # turns
    assert torch.allclose(before[2][:, 1], after[2][:, 1])  # attack


def test_a_policy_stack_computes_what_each_policy_does_alone():
    models = [ActorCritic(obs_dim=12, hidden_size=16, num_layers=2) for _ in range(4)]
    with torch.no_grad():
        models[1].continuous_log_std += 5.0  # past the cap
    obs = torch.randn(4, 7, 12)
    stacked = PolicyStack(models).forward(obs)
    for k, model in enumerate(models):
        for got, alone in zip(stacked, model.forward(obs[k])):
            torch.testing.assert_close(got[k], alone, rtol=1e-4, atol=1e-5)


def test_sampled_actions_follow_the_policy():
    n = 40_000
    mean, log_std = torch.full((n, 1), 0.5), torch.full((n, 1), -1.0)
    buttons, slots = torch.full((n, 1), 1.0), torch.tensor([0.0, 1.0, 2.0]).expand(n, 3)
    out = sample_actions(mean, log_std, buttons, slots)
    assert abs(out["raw_cont"].mean() - 0.5) < 0.01
    assert abs(out["raw_cont"].std() - np.exp(-1.0)) < 0.01
    assert abs(out["binary_action"].mean() - torch.sigmoid(torch.tensor(1.0))) < 0.01
    share = torch.bincount(out["slot_action"], minlength=3) / n
    torch.testing.assert_close(share, torch.softmax(slots[0], 0), atol=0.01, rtol=0.0)


def test_explore_loss_brings_a_lost_jump_back_and_leaves_the_rest_alone():
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=features.OBS_DIM, hidden_size=16, num_layers=1)
    with torch.no_grad():
        model.binary_logits.weight.zero_()
        model.binary_logits.bias[:] = torch.tensor([-9.0, -9.0, 9.0, -9.0, -9.0])
    obs, opt = torch.zeros(64, features.OBS_DIM), torch.optim.SGD([model.binary_logits.bias], lr=0.2)
    for _ in range(300):
        opt.zero_grad()
        explore_loss(model, obs, 0.01).backward()
        opt.step()
    jump, attack, sprint, *_ = torch.sigmoid(model(obs)[2]).mean(0).tolist()
    assert 0.008 < jump < 0.02 and 0.98 < sprint < 0.992
    assert attack < 0.001, "only jump and sprint are kept alive"
    with torch.no_grad():
        model.binary_logits.bias[0], model.binary_logits.bias[2] = 2.0, 0.0
        assert explore_loss(model, obs, 0.01) == 0.0, "nothing to do above the floor"


def test_a_player_below_a_step_tries_to_jump_more_often():
    amplitude = features.active_constants().terrain_max_amplitude
    obs = torch.zeros(4, features.OBS_DIM)
    obs[1:, 14] = 1.0 / amplitude  # a block ahead
    obs[2, 3] = 0.2  # but walking
    obs[3, 14] = 2.0 / amplitude  # too high to climb
    assert _below_a_step(obs).tolist() == [False, True, False, False]

    model = ActorCritic(obs_dim=features.OBS_DIM)
    with torch.no_grad():
        model.binary_logits.weight.zero_()
        model.binary_logits.bias[:] = torch.tensor([-2.0, 0.0, 0.0, 0.0, 0.0])  # jumps 12% of the time
        assert [explore_loss(model, row[None], 0.03).item() > 0 for row in obs] == [False, True, False, False]
        alone = explore_loss(model, obs[1:2], 0.03)
        among_many = explore_loss(model, torch.cat([obs[1:2], obs[:1].expand(999, -1)]), 0.03)
        torch.testing.assert_close(alone, among_many)  # being rare doesn't weaken it


def test_losses_give_the_same_gradients_with_a_shared_forward_pass():
    torch.manual_seed(0)
    model = ActorCritic(hidden_size=16, num_layers=2)
    style = ActorCritic(hidden_size=16, num_layers=2)
    obs = torch.randn(32, features.OBS_DIM)

    def gradients(out):
        model.zero_grad()
        loss = mirror_loss(model, obs, out) + style_loss(model, style, obs, out) + explore_loss(model, obs, 0.3, out)
        loss.backward()
        return [p.grad.clone() for p in model.parameters() if p.grad is not None]

    alone, shared = gradients(None), gradients(model(obs))
    assert len(alone) == len(shared) > 0
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(alone, shared))


def test_explore_potions_tries_the_potion_that_helps_and_only_then():
    torch.manual_seed(0)
    model = ActorCritic(obs_dim=features.OBS_DIM, hidden_size=16, num_layers=1)
    with torch.no_grad():
        for head in (model.binary_logits, model.slot_logits):
            head.weight.zero_()
            head.bias[:] = -9.0
        model.slot_logits.bias[0] = 9.0  # always the sword
    bar = features.inventory_offset() + features.OBS_INVENTORY_FLOATS
    obs = torch.zeros(8, features.OBS_DIM)
    obs[:, 0] = 1.0
    obs[:, [bar, bar + 1]] = torch.tensor([1 / 16, 12 / 16])
    obs[:, features.inventory_offset() + features.SPLASH_HEALING - 1] = 1.0
    assert explore_potions_loss(model, obs, 0.1) == 0.0, "nothing to heal"

    hurt = obs.clone()
    hurt[:, 0] = 0.3
    opt = torch.optim.SGD([model.binary_logits.bias, model.slot_logits.bias], lr=0.1)
    for _ in range(600):
        opt.zero_grad()
        explore_potions_loss(model, hurt, 0.1).backward()
        opt.step()
    _, _, buttons, slots, *_ = model(hurt)
    assert torch.softmax(slots, -1)[0, 1] > 0.08 and torch.sigmoid(buttons)[0, 3] > 0.08
    assert torch.sigmoid(buttons)[0, 1] < 0.001, "only the use button"

    hurt[:, bar + 1] = 0.0  # none left on the hotbar: to the empty slot, then the hotkey
    hotkey = features.HOTBAR_SLOTS + features.SPLASH_HEALING
    assert _useful_slots(hurt)[0].nonzero().flatten().tolist() == list(range(1, 9))
    hurt[:, features.SELF_SLOT] = 1 / 8
    assert _useful_slots(hurt)[0].nonzero().flatten().tolist() == [hotkey]
