"""独立训练的参数、验证一致性和中断恢复。测试不训练模型。"""
from copy import deepcopy
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from scripts import train
from scripts import train_iqn_replication as replica


class SmallEnv(gym.Env):
    """回合长短不一，以检查先结束的环境是否额外消耗了随机数。"""
    observation_space = gym.spaces.Box(-1, 1, (8, 5), dtype=np.float32)
    action_space = gym.spaces.Discrete(5)

    def reset(self, *, seed=None, options=None):
        self.length = 1 + (seed or 0) % 4
        self.steps = self.score = 0
        return np.zeros((8, 5), np.float32), {}

    def set_shield_trigger(self, value):
        assert not value

    def get_episode_metrics(self):
        return {"cumulative_return": self.score, "crash_rate_pct": 100.0 * (self.length < 4)}

    def step(self, action):
        self.steps += 1
        self.score += self.steps + int(action)
        done = self.steps == self.length
        info = {"episode_metrics": self.get_episode_metrics()} if done else {}
        return np.full((8, 5), self.steps / 4, np.float32), 0.0, done and self.length < 4, done and self.length == 4, info


def test_validation_keeps_model_order_and_random_state():
    a = train.build_agent("iqn", "mlp", 8, seed=3)
    b = deepcopy(a)
    rng = torch.get_rng_state()
    expected = train.validate_agent(a, SmallEnv(), replica.SEEDS_VAL, 1.0, "no")
    actual = replica.validate_parallel(b, SmallEnv(), replica.SEEDS_VAL, 1.0, "no")
    assert actual == expected
    assert a.np_rng.bit_generator.state == b.np_rng.bit_generator.state
    assert torch.equal(torch.get_rng_state(), rng)


def test_locked_schedule_and_seeds():
    starts = []
    for s in (3, 4, 5):
        task = replica.task_for(s)
        assert task["group_id"] == "T3-iqn" and not task["legacy_reset_seeds"]
        assert task["num_envs"] == 8 and task["total_timesteps"] == 30000
        assert task["checkpoint_every"] == 3000 and task["validation_seeds"] == list(range(10000, 10020))
        starts.append(replica.training_reset_seed(s, task["num_envs"]))
    assert starts == [1030001, 1040001, 1050001]
    with pytest.raises(ValueError):
        replica.task_for(0)


def test_interruption_and_out_of_order_completion(tmp_path, monkeypatch):
    dest = tmp_path / "results/replication"
    monkeypatch.setattr(replica, "ROOT", tmp_path)
    monkeypatch.setattr(replica, "OUTPUT", dest)
    monkeypatch.setattr(replica, "MANIFEST", dest / "checkpoint_manifest.json")
    calls = []

    def fake_run(task, *, validate, recovery):
        s = task["seed"]
        calls.append(s)
        folder = Path(task["checkpoint_dir"])
        log = Path(task["log_dir"]) / f"T3-iqn_seed{s}.jsonl"
        log.parent.mkdir(exist_ok=True)
        if len(calls) == 1:
            log.write_text("partial\n")
            raise SystemExit(143)
        rows = [dict(step=i, updates=i//2, buffer_size=i, validation_mean_return=min(6000, i))
                for i in range(3000, 30001, 3000)]
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        weight = folder / "ckpt_006000.pt"
        weight.write_bytes(b"selected")
        record = dict(status="ok", seed=s, group_id="T3-iqn", num_envs=8, train_shield=False,
                      total_timesteps=30000, gradient_updates=15000, final_step=30000,
                      best_step=6000, best_validation_return=6000, final_validation_return=6000,
                      initial_reset_seed=replica.training_reset_seed(s, 8),
                      best_checkpoint=weight.relative_to(tmp_path).as_posix(),
                      final_checkpoint=(folder / "final_030000.pt").relative_to(tmp_path).as_posix())
        (folder / "run_summary.json").write_text(json.dumps(record))
        return record

    monkeypatch.setattr(train, "run_one", fake_run)
    with pytest.raises(SystemExit):
        replica.train_seed(4)
    assert not replica.MANIFEST.exists()
    for seed in (4, 3, 4):
        assert replica.train_seed(seed)["sha256"] == sha256(b"selected").hexdigest()
    assert calls == [4, 4, 3]
    assert list(replica.entries()) == [3, 4]
    assert next((dest / "interrupted").glob("*/*.jsonl")).read_text() == "partial\n"
    assert not (tmp_path / "results/checkpoint_manifest.json").exists()
    (tmp_path / replica.entries()[4]["best_checkpoint"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        replica.train_seed(4)


def test_restore_preserves_next_transition_and_optimizer_step(tmp_path):
    from gymnasium.vector import AsyncVectorEnv, AutoresetMode

    def next_step(vec, agent, buffer, obs):
        actions = agent.select_actions(obs, epsilon=0.5)[0]
        state, reward, terminated, truncated, _ = vec.step(actions)
        for i, action in enumerate(actions):
            buffer.add(obs[i], action, reward[i], state[i], terminated[i], np.ones(5, bool), truncated[i])
        loss = agent.update(buffer.sample(4))
        return state, actions, loss, deepcopy(agent.online.state_dict())

    def vector():
        return AsyncVectorEnv([SmallEnv] * 2, context="fork", autoreset_mode=AutoresetMode.SAME_STEP)

    store = replica.LocalState(tmp_path / "state", replica.task_for(4))
    log = tmp_path / "progress.jsonl"
    log.write_text("first\n")
    agent = train.build_agent("iqn", "mlp", 8, seed=4)
    buffer = train.ReplayBuffer(8, (8, 5), seed=131)
    with closing(vector()) as v:
        obs, _ = v.reset(seed=6)
        obs = next_step(v, agent, buffer, obs)[0]
        store.save(v, log, (agent, buffer, obs))
        expected = next_step(v, agent, buffer, obs)
    with closing(vector()) as v:
        v.reset(seed=0)
        log.write_text("stale\n")
        actual = next_step(v, *store.restore(v, log))
    assert log.read_text() == "first\n"
    for i in (0, 1, 2):
        np.testing.assert_array_equal(actual[i], expected[i])
    for k in expected[3]:
        assert torch.equal(actual[3][k], expected[3][k])
