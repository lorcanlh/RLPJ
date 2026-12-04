import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

from envs.vector_transitions import VectorTransitionProcessor


class Tiny(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(1, np.float32), {"safe_mask": np.ones(5, bool)}

    def step(self, action):
        self.t += 1
        terminated = self.t >= 2
        obs = np.full(1, 0.9 if terminated else 0.1, np.float32)
        mask = np.array([True, False, True, False, True]) if terminated else np.ones(5, bool)
        return obs, 1.0, terminated, False, {"safe_mask": mask}


def test_same_step_uses_final_obs_and_final_info_mask():
    venv = AsyncVectorEnv([Tiny, Tiny], context="fork", autoreset_mode=AutoresetMode.SAME_STEP)
    processor = VectorTransitionProcessor(2, "SameStep")
    obs, info = venv.reset(seed=7)
    assert info["safe_mask"].shape == (2, 5)
    _, _, _, _, info = venv.step(np.array([0, 0]))
    out, rewards, term, trunc, info = venv.step(np.array([0, 0]))
    result = processor.process(out, term, trunc, info)
    assert result.valid.all()
    assert np.allclose(result.next_obs[:, 0], 0.9)
    assert np.all(result.terminated)
    assert not np.any(result.next_safe_mask[:, [1, 3]])
    assert np.all(result.next_safe_mask[:, [0, 2, 4]])
    # SAME_STEP also returns the freshly reset state's observation and mask separately.
    assert np.allclose(result.current_obs[:, 0], 0.0)
    assert np.all(result.current_safe_mask)
    venv.close()


def test_next_step_skips_cross_episode_pseudo_transition():
    venv = AsyncVectorEnv([Tiny], context="fork", autoreset_mode=AutoresetMode.NEXT_STEP)
    processor = VectorTransitionProcessor(1, "NextStep")
    venv.reset(seed=7)
    venv.step(np.array([0]))
    out, rewards, term, trunc, info = venv.step(np.array([0]))
    terminal = processor.process(out, term, trunc, info)
    assert terminal.valid.all() and np.allclose(out[:, 0], 0.9)
    out, rewards, term, trunc, info = venv.step(np.array([0]))
    pseudo = processor.process(out, term, trunc, info)
    assert not pseudo.valid.any() and np.allclose(rewards, 0.0)
    venv.close()
