"""Tests for on-policy trajectories, model selection and paired evaluation."""
import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch

from agents.ppo_agent import ActorCritic, PPO, PPOConfig, clipped_objective, compute_gae
from configs.exp_registry import SEEDS_HOLDOUT, SEEDS_TEST, SEEDS_VAL, TRAIN_GROUPS
from scripts import evaluate_ppo as ev
from scripts import train_ppo as tr


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_gae_termination_truncation_and_rollout_boundary():
    # The second row ends three episodes by collision, timeout and both, respectively.
    reward = torch.tensor([[1., 1., 1.], [2., 2., 2.], [90., 90., 90.]])
    values = torch.tensor([[1., 1., 1.], [3., 3., 3.], [0., 0., 0.]])
    after = torch.tensor([[3., 3., 3.], [8., 8., 8.], [2., 2., 2.]])
    terminated = torch.zeros_like(reward, dtype=torch.bool)
    truncated = torch.zeros_like(terminated)
    terminated[1] = torch.tensor([True, False, True])
    truncated[1] = torch.tensor([False, True, True])
    adv, target = compute_gae(reward, values, after, terminated, truncated, 0.9, 0.5)
    # The 90 in the next episode cannot enter either preceding estimate.
    torch.testing.assert_close(adv[1], torch.tensor([-1., 6.2, -1.]))
    torch.testing.assert_close(adv[0], torch.tensor([2.25, 5.49, 2.25]))
    torch.testing.assert_close(target[1], torch.tensor([2., 9.2, 2.]))
    torch.testing.assert_close(target[2], torch.full((3,), 91.8))


def test_ppo_ratio_clipping_has_correct_signs_and_gradients():
    ratio = torch.tensor([1.5, 0.5, 1.5, 0.5], requires_grad=True)
    result = clipped_objective(ratio.log(), torch.zeros(4),
                               torch.tensor([1., 1., -1., -1.]), 0.2)
    assert result.item() == pytest.approx((1.2 + 0.5 - 1.5 - 0.8) / 4)
    result.backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([0., 0.25, -0.25, 0.]))


class OneStep:
    """A timeout whose final observation differs from every reset observation."""

    def reset(self, seed=None):
        return np.zeros((8, 5), np.float32), {}

    def step(self, action):
        return np.full((8, 5), 0.7, np.float32), 1.0, False, True, {}


def test_sampling_keeps_final_observation_separate_from_reset(monkeypatch):
    monkeypatch.setattr(tr, "HORIZON", 3)
    monkeypatch.setattr(tr, "new_env", lambda **kw: OneStep())
    model = ActorCritic()
    weights = tr.as_arrays(model)
    batch, (_, current) = tr.collect((weights, None, 1000001, 111))
    with torch.no_grad():
        final_value = model.critic(torch.full((1, 8, 5), 0.7)).item()
    assert np.all(batch["obs"] == 0) and np.all(current == 0)
    assert batch["truncated"].all() and not batch["terminated"].any()
    np.testing.assert_allclose(batch["next_values"], final_value)
    assert not np.allclose(batch["values"], batch["next_values"])


def test_training_seed_ranges_and_reference_environment():
    initial = tr.training_seeds()
    assert initial == {s: list(range(1000001 + 10000*s, 1000006 + 10000*s)) for s in (0, 1, 2)}
    sets = [set(sum(initial.values(), [])), set(SEEDS_VAL), set(SEEDS_TEST), set(SEEDS_HOLDOUT)]
    assert len(set.union(*sets)) == sum(map(len, sets))
    assert tr.TOTAL == 30000 and tr.PERIOD == 3000 and tr.ROLLOUT == 500
    assert tr.CONFIG.gamma == 0.9
    assert tr.PRESET == TRAIN_GROUPS["T3-iqn"]["train_env"] == "Nominal"
    assert all(TRAIN_GROUPS["T3-iqn"][k] == v for k, v in tr.env_kwargs("decoupled").items())
    env = tr.new_env()
    try:
        obs, _ = env.reset(seed=initial[0][0])
        assert obs.shape == (8, 5) and env.action_space.n == 5
        assert env.unwrapped.config["duration"] == 40
        assert not env.unwrapped.config["normalize_reward"]
        obs, reward, _, _, info = env.step(1)
        assert reward == info["decoupled_reward"]
        # A saved stream must preserve both the current state and its subsequent unseeded reset.
        restored = pickle.loads(pickle.dumps(env))
        np.testing.assert_array_equal(env.reset()[0], restored.reset()[0])
        restored.close()
    finally:
        env.close()


def test_policy_mode_is_unmasked_deterministic_and_checkpoint_ties_keep_first(tmp_path):
    learner = PPO(0)
    with torch.no_grad():
        learner.model.actor[-1].bias[4] = 10
    obs = np.ones((8, 5), np.float32)
    assert learner.model.mode(obs) == 4
    rows = []
    (tmp_path / "checkpoints").mkdir()
    for step, scores in [(3000, [1., 2.]), (6000, [4., 0.]), (9000, [2., 2.])]:
        rows.append({"step": step})
        records = [{"cumulative_return": r, "crash_rate_pct": 0.} for r in scores]
        tr.selection(learner, rows, records, 0, step, tmp_path)
    assert tr.best_candidate(rows)["step"] == 6000
    data = torch.load(tmp_path / "checkpoints/ppo_seed0.pt", weights_only=True)
    assert data["checkpoint_step"] == 6000
    copy = ActorCritic()
    copy.load_state_dict(data["model"])
    assert copy.mode(obs) == learner.model.mode(obs)


def test_minibatch_update_and_resume_are_deterministic():
    cfg = replace(PPOConfig(), epochs=2, minibatch=5)
    learner = PPO(7, cfg)
    obs = torch.randn(5, 2, 8, 5)
    with torch.no_grad():
        dist, values = learner.model(obs.flatten(0, 1))
        actions = dist.sample()
        batch = dict(obs=obs, actions=actions.view(5, 2), log_probs=dist.log_prob(actions).view(5, 2),
                     rewards=torch.randn(5, 2), values=values.view(5, 2),
                     next_values=torch.randn(5, 2), terminated=torch.zeros(5, 2, dtype=torch.bool),
                     truncated=torch.zeros(5, 2, dtype=torch.bool))
    before = tr.as_arrays(learner.model)
    stats = learner.update(batch)
    assert all(np.isfinite(v) for v in stats.values()) and learner.updates == 4
    assert not np.array_equal(before["actor.1.weight"], tr.as_arrays(learner.model)["actor.1.weight"])
    restored = pickle.loads(pickle.dumps(learner))
    assert learner.update(batch) == restored.update(batch)
    for key, weight in learner.model.state_dict().items():
        torch.testing.assert_close(weight, restored.model.state_dict()[key], rtol=0, atol=0)


def test_split_integrity_and_average_of_episode_speeds(monkeypatch):
    monkeypatch.setattr(ev, "SPLITS", {"test": [20000, 20001], "holdout": [30000, 30001]})
    chosen = {s: 3000 * (s + 1) for s in (0, 1, 2)}
    rows = []
    for split, seeds in ev.SPLITS.items():
        for s in chosen:
            for i, seed in enumerate(seeds):
                rows.append(dict(split=split, train_seed=s, checkpoint_step=chosen[s], episode_seed=seed,
                                 eval_env="Nominal", shield_mode="no", shield_trigger_pct=0,
                                 crashed=i, crash_rate_pct=i*100, terminated=i, truncated=1-i,
                                 episode_length=40 if not i else 1, cumulative_return=2.0-i,
                                 mean_speed_ms=20.0+i*10, danger_ttc_pct=0., actual_lc_per_min=0.,
                                 invalid_lc_pct=0., min_front_gap_m=12., lc_commands=0,
                                 policy="mode", sampling_seed=None, mean_max_action_probability=0.7,
                                 mean_accelerate_probability=0.1,
                                 action_sequence=" ".join(["1"] * (1 if i else 40)),
                                 action_0_count=0, action_1_count=1 if i else 40,
                                 action_2_count=0, action_3_count=0, action_4_count=0))
    ev.check_episodes(rows, chosen, "mode")
    summary = ev.aggregate(rows, "mode")["splits"]["test"]
    assert summary["mean_speed_ms"] == 25 and summary["crashes"] == 3
    assert summary["action_1_count"] == 123
    with pytest.raises(ValueError):
        ev.check_episodes(rows[:-1] + [rows[0]], chosen, "mode")
    with pytest.raises(ValueError):
        ev.check_episodes(rows[:-1] + [dict(rows[-1], episode_seed=10000)], chosen, "mode")
    with pytest.raises(ValueError):
        ev.check_episodes(rows[:-1] + [dict(rows[-1], action_0_count=1)], chosen, "mode")


def test_sampling_streams_are_distinct_repeatable_and_reserved_for_test():
    seeds = [tr.action_sampling_seed(s, e)
             for s in tr.SEEDS_TRAIN for e in SEEDS_TEST + SEEDS_HOLDOUT]
    assert len(set(seeds)) == 600
    assert tr.action_sampling_seed(2, 30099) == 2230099
    assert not set(seeds).intersection(SEEDS_VAL + SEEDS_TEST + SEEDS_HOLDOUT)
    model = ActorCritic()
    obs = np.ones((8, 5), np.float32)

    def sample(seed):
        rng = torch.Generator().manual_seed(seed)
        return [model.sample(obs, rng) for _ in range(40)]

    actions = sample(seeds[0])
    torch.manual_seed(99)
    assert sample(seeds[0]) == actions and sample(seeds[1]) != actions
    with pytest.raises(ValueError):
        tr.run_episode((tr.as_arrays(model), 0, 3000, "validation", 10000), "sample")


class TinyStream:
    """Fast two-step test fixture. No project results or real test seeds are used."""
    config = {"duration": 2}

    @property
    def unwrapped(self):
        return self

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps, self.return_, self.lane_changes = 0, 0.0, 0
        return self.rng.random((8, 5), dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        self.lane_changes += int(action in (0, 2))
        reward = 1.0 if action == 3 else -0.5
        self.return_ += reward
        metrics = dict(episode_length=self.steps, cumulative_return=self.return_, mean_speed_ms=1.,
                       crash_rate_pct=100., crashed=1., terminated=1., truncated=0.,
                       danger_ttc_pct=1., actual_lc_per_min=0., invalid_lc_pct=0.,
                       shield_trigger_pct=0., min_front_gap_m=1., lc_commands=self.lane_changes)
        return self.rng.random((8, 5), dtype=np.float32), reward, self.steps == 2, False, {
            "episode_metrics": metrics}

    def close(self):
        pass


@pytest.mark.parametrize("reward_mode", ["decoupled", "source"])
def test_end_to_end_recovery_and_record_verification(monkeypatch, tmp_path, reward_mode):
    """Compare an uninterrupted tiny experiment with one interrupted after a full batch."""
    from concurrent.futures import ThreadPoolExecutor
    params = dict(SEEDS_TRAIN=[0], SEEDS_VAL=[33, 34], N_ENVS=1, ROLLOUT=4, PERIOD=4, TOTAL=8,
                  CONFIG=replace(PPOConfig(), epochs=2, minibatch=2))
    for module in (tr, ev):
        for key, val in params.items():
            monkeypatch.setattr(module, key, val)
        monkeypatch.setattr(module, "ProcessPoolExecutor",
                            lambda workers, **kw: ThreadPoolExecutor(max_workers=workers))
    monkeypatch.setattr(tr, "HORIZON", 4)
    def simulator(**kw):
        assert kw["reward_mode"] == reward_mode
        return TinyStream()

    monkeypatch.setattr(tr, "new_env", simulator)
    monkeypatch.setattr(ev, "SPLITS", {"test": [44, 45], "holdout": [55, 56]})
    baseline = tmp_path / "continuous"
    recovered = tmp_path / "resumed"
    tr.train(baseline, workers=1, resume=False, reward_mode=reward_mode)
    collect = tr.collect

    def interrupt_second_rollout(task, **kw):
        if task[-1] == 1:
            raise InterruptedError
        return collect(task, **kw)

    monkeypatch.setattr(tr, "collect", interrupt_second_rollout)
    with pytest.raises(InterruptedError):
        tr.train(recovered, workers=1, resume=False, reward_mode=reward_mode)
    assert (recovered / ".training_state.tmp").is_file()
    monkeypatch.setattr(tr, "collect", collect)
    with pytest.raises(ValueError, match="原来的奖励"):
        other_mode = "source" if reward_mode == "decoupled" else "decoupled"
        tr.train(recovered, workers=1, resume=True, reward_mode=other_mode)
    tr.train(recovered, workers=1, resume=True, reward_mode=reward_mode)
    assert not (recovered / ".training_state.tmp").exists()
    for file in ("validation.csv", "training_seed0.jsonl"):
        assert (baseline / file).read_bytes() == (recovered / file).read_bytes()
    reference = ev.validate_selection(baseline, reward_mode)
    models = ev.validate_selection(recovered, reward_mode)
    for key, weight in reference[0][1].items():
        np.testing.assert_array_equal(weight, models[0][1][key])
    with pytest.raises(ValueError, match="训练设置"):
        ev.validate_selection(recovered, other_mode)
    for policy in (("mode", "sample") if reward_mode == "decoupled" else ("mode",)):
        ev.evaluate(recovered, 1, False, models, policy, reward_mode)
        ev.evaluate(recovered, 1, True, models, policy, reward_mode)
    if reward_mode == "source":
        with pytest.raises(ValueError, match="仅评估策略众数"):
            ev.evaluate(recovered, 1, False, models, "sample", reward_mode)
        assert not list(recovered.glob("sampled_*"))


def _child_reward_probe(reward_mode):
    env = tr.new_env(reward_mode=reward_mode)
    try:
        obs, _ = env.reset(seed=6789012)
        _, reward, _, _, info = env.step(1)
        cfg = env.unwrapped.config
        return (obs, reward, info[reward_mode + "_reward"], cfg["normalize_reward"],
                cfg["collision_reward"], info["reward_mode"])
    finally:
        env.close()


def test_child_process_uses_requested_reward_and_same_initial_observation():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    with ProcessPoolExecutor(1, mp_context=get_context("fork")) as pool:
        dec, norm = pool.map(_child_reward_probe, ["decoupled", "source"])
    np.testing.assert_array_equal(dec[0], norm[0])
    assert dec[1] == dec[2] and norm[1] == norm[2] and norm[1] != dec[1]
    assert dec[3:] == (False, -1., "decoupled")
    assert norm[3:] == (True, -3., "source")
    assert tr.default_output("source").name == "ppo_norm"
    assert tr.default_output("decoupled").name == "ppo"
    assert all(TRAIN_GROUPS["T1-norm"][k] == v for k, v in tr.env_kwargs("source").items())


@pytest.mark.parametrize("policy", ["mode", "sample"])
def test_probabilities_are_measured_before_decisions_without_extra_draws(monkeypatch, policy):
    monkeypatch.setattr(tr, "new_env", lambda **kw: TinyStream())
    model = ActorCritic()
    with torch.no_grad():
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.copy_(torch.arange(5, dtype=torch.float32))
    p = torch.softmax(torch.arange(5, dtype=torch.float32), dim=0)
    rng = torch.Generator().manual_seed(tr.action_sampling_seed(0, 44))
    expected = [4, 4] if policy == "mode" else [torch.multinomial(p, 1, generator=rng).item()
                                               for _ in range(2)]
    row = tr.run_episode((tr.as_arrays(model), 0, 3000, "test", 44), policy)
    assert list(map(int, row["action_sequence"].split())) == expected
    assert row["mean_max_action_probability"] == pytest.approx(p[4].item())
    assert row["mean_accelerate_probability"] == pytest.approx(p[3].item())


@pytest.mark.parametrize("split,seed", [("test", 20000), ("holdout", 30000)])
def test_action_example_replays_both_sequences_and_detects_changes(monkeypatch, tmp_path, split, seed):
    monkeypatch.setattr(tr, "new_env", lambda **kw: TinyStream())
    monkeypatch.setattr(ev, "new_env", lambda **kw: TinyStream())
    step, weights = 3000, tr.as_arrays(ActorCritic())
    models = {1: (step, weights)}
    for policy, prefix in (("mode", ""), ("sample", "sampled_")):
        row = tr.run_episode((weights, 1, step, split, seed), policy)
        tr.write_csv(tmp_path / (prefix + "episodes.csv"), [row])
    data = ev.action_example(tmp_path, models, split)
    assert data["sampling_seed"] == 2100000 + seed and data["checkpoint_step"] == step
    assert sum(data["probabilities"]) == pytest.approx(1.)
    assert data["mode_actions"][0] == np.argmax(data["probabilities"])
    assert len(data["sample_actions"]) == len(data["mode_actions"]) == 2
    row["action_sequence"] = "4"
    tr.write_csv(tmp_path / "sampled_episodes.csv", [row])
    with pytest.raises(ValueError, match="动作序列"):
        ev.action_example(tmp_path, models, split)
