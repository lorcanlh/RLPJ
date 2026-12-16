"""离线核对的反例和边界测试。可直接用 python3 -ISB 运行。"""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_tradeoff as check


class TestTradeoff(unittest.TestCase):
    def test_id_coverage_and_last_second_collision(self):
        rows = [("test", dict(train_seed=s, episode_seed=20000, mean_speed_ms=22, episode_length=40,
                              crashed=1, terminated=1, truncated=1, crash_rate_pct=100,
                              cumulative_return=2, shield_mode="no", shield_trigger_pct=0))
                for s in check.TRAIN]
        expected = {"test": [20000]}
        self.assertEqual(len(check.panels(reversed(rows), expected)["test"]), 3)
        for bad in [rows[:-1], rows[1:] + rows[1:2]]:
            with self.assertRaises(ValueError):
                check.panels(bad, expected)
        for edit in (dict(episode_seed=30000), dict(terminated=0), dict(mean_speed_ms="nan")):
            with self.assertRaises(ValueError):
                check.panels([("test", {**rows[0][1], **edit}), *rows[1:]], expected)

    def test_calibration_uses_only_speeds_for_each_model(self):
        # 候选档位按实测均速排序，低于或高于支持范围时只使用相应端点。
        speeds = dict(zip(check.OPTIONS, (20, 18, 22, 24)))
        data = {k: {(s, e): {"mean_speed_ms": v} for s in check.TRAIN for e in check.CALIBRATION}
                for k, v in speeds.items()}
        targets = (17, 20.5, 26)
        data["target"] = {(s, e): {"mean_speed_ms": targets[s]} for s in check.TRAIN for e in check.CALIBRATION}
        fits = {}
        for s, (lo, hi) in enumerate([("brake_22.5", "brake_22.5"), ("brake_17.5", "brake_27.5"),
                                      ("unmodified", "unmodified")]):
            fits[str(s)] = dict(low=lo, high=hi, weight_high=0.25 if s == 1 else 0, in_range=s == 1,
                                target_ms=targets[s], candidates_ms=speeds)
        saved = dict(target_alpha=0.25, tolerance_ms=0.5, calibration_ids=[40000, 40099], fits=fits)
        self.assertEqual(check.check_calibration(data, saved)[1][-1], 0.25)
        fits["1"]["weight_high"] = 0.5
        with self.assertRaisesRegex(ValueError, "权重"):
            check.check_calibration(data, saved)

    def test_ppo_validation_tie_keeps_earliest_checkpoint(self):
        env = dict(k=8, reward_mode="decoupled", normalize_reward=False, collision_reward=-1.0,
                   crash_penalty=3.0, lc_penalty=0.05, p_brake_override=None)
        record = dict(seed=0, status="ok", algorithm="ppo", train_shield=False, train_env="Nominal",
                      group_id="PPO", env_kwargs=env,
                      val_env="Nominal", config=dict(k=8, actions=5, epochs=10, minibatch=100),
                      num_envs=5, rollout_length=100, total_timesteps=30000, gradient_updates=3000,
                      checkpoint_every=3000, validation_seeds=list(check.VALID),
                      initial_reset_seeds=list(range(1000001, 1000006)), best_step=3000,
                      best_validation_return=1)
        logs, validation = [], {}
        for step in range(500, 30001, 500):
            row = dict(step=step, train_seed=0, updates=step // 10, rollout_steps=500,
                       action_counts=[100] * 5)
            if step in check.STEPS:
                row.update(validation_mean_return=1, validation_std_return=0,
                           validation_crash_rate_pct=0, selected_at_step=step == 3000)
                validation[step] = {(0, e): dict(cumulative_return=1, crash_rate_pct=0) for e in check.VALID}
            logs.append(row)
        self.assertEqual(check.check_training(record, logs, validation), 3000)
        norm = dict(record, group_id="PPO-norm")
        with self.assertRaisesRegex(ValueError, "奖励"):
            check.check_training(norm, logs, validation, "PPO-norm")
        norm["env_kwargs"] = dict(env, reward_mode="source", normalize_reward=True, collision_reward=-3)
        self.assertEqual(check.check_training(norm, logs, validation, "PPO-norm"), 3000)
        with self.assertRaisesRegex(ValueError, "最高平均回报"):
            check.check_training(dict(record, best_step=6000), logs, validation)
        validation[3000][0, 10000]["cumulative_return"] = 9
        with self.assertRaisesRegex(ValueError, "验证结果"):
            check.check_training(record, logs, validation)

    def test_ppo_diagnostic_cannot_replace_main_curve(self):
        def totals(n):
            return dict(episodes=n, crashes=0, crash_rate_pct=0, mean_speed_ms=22,
                        **dict.fromkeys(check.COUNTS, 8 * n))

        row = dict(crashed=0, mean_speed_ms=22, **dict.fromkeys(check.COUNTS, 8))
        tests = {split: {(s, e): row for s in check.TRAIN for e in ids} for split, ids in check.TESTS.items()}
        selected = dict.fromkeys(check.TRAIN, 3000)
        per_seed = [dict(totals(100), train_seed=s, checkpoint_step=3000) for s in check.TRAIN]
        summary = dict(algorithm="ppo", policy="sample", eval_env="Nominal",
                       splits={split: dict(totals(300), per_seed=per_seed) for split in tests})
        check.check_summary(tests, summary, selected, "sample")
        with self.assertRaises(ValueError):
            check.check_summary(tests, summary, selected, "mode")
        per_seed[1]["crashes"] = 1
        with self.assertRaises(ValueError):
            check.check_summary(tests, summary, selected, "sample")

    def test_speed_dispersion_retains_randomization_between_thresholds(self):
        slow = dict(mean_speed_ms=19, episode_length=40, crashed=0, overrides=4)
        fast = dict(mean_speed_ms=23, episode_length=10, crashed=1, overrides=1)
        mixed = check.mixed_episode(slow, fast, .5)
        self.assertEqual(mixed["distance_m"], 495)
        self.assertEqual(mixed["mean_speed_ms"], 21)
        row = dict(episode_speed_sd_ms=2., mean_duration_s=25, est_distance_m=495,
                   time_weighted_speed_ms=19.8, intervention_pct=10., split="test", series="matched")
        check.check_moments(row, [mixed])
        # 若先将两个阈值的回合合并，再直接计算均速的方差，就会得到错误的零。
        with self.assertRaisesRegex(ValueError, "速度分布"):
            check.check_moments(dict(row, episode_speed_sd_ms=0), [mixed])

    def test_mixed_risk_has_no_integer_event_count(self):
        points = {("test", "matched", None): [dict(crashed=0.25, mean_speed_ms=20),
                                             dict(crashed=0, mean_speed_ms=22)]}
        row = dict(split="test", series="matched", setting="", n=2, crashes="",
                   crash_rate_pct=12.5, mean_speed_ms=21)
        check.check_points([row], points)
        for bad in ([], [row, row], [dict(row, n=4)], [dict(row, crashes=0)],
                    [dict(row, mean_speed_ms=22)], [dict(row, crash_rate_pct=25)]):
            with self.assertRaises(ValueError):
                check.check_points(bad, points)


if __name__ == "__main__":
    unittest.main()
