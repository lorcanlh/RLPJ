"""独立复核 T3-iqn。训练参数沿用原实验，模型和日志按种子分别保存。

在 pj 目录运行 python -m scripts.train_iqn_replication --seeds 3 4 5。
同一命令再次运行时跳过已完成的种子。不同种子也可用独立进程同时训练。
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from configs.exp_registry import SEEDS_VAL, TRAIN_HYPERPARAMS, training_reset_seed

GROUP = "T3-iqn"
SEEDS = (3, 4, 5)
N_ENVS = 8
OUTPUT = ROOT / "results/replication"
MANIFEST = OUTPUT / "checkpoint_manifest.json"


def task_for(seed):
    if seed not in SEEDS:
        raise ValueError(f"复核实验没有训练种子 {seed}")
    hp = TRAIN_HYPERPARAMS
    if (hp["total_timesteps"], hp["checkpoint_every"], hp["utd"]) != (30000, 3000, 0.5) or (
            SEEDS_VAL != list(range(10000, 10020)) or hp["alpha_eval_validation"] != 1.0):
        raise ValueError("训练预算或验证设置已改变")
    return dict(group_id=GROUP, seed=seed, num_envs=N_ENVS, legacy_reset_seeds=False,
                total_timesteps=hp["total_timesteps"], checkpoint_every=hp["checkpoint_every"],
                validation_seeds=list(SEEDS_VAL), log_dir=str(OUTPUT / "training_logs"),
                checkpoint_dir=str(OUTPUT / "checkpoints" / f"{GROUP}_seed{seed}"))


def validate_parallel(agent, env, seeds, alpha_eval, shield_mode):
    """每次并行推进五个验证环境。在主进程逐个决策，保留原有的随机数消耗。"""
    import numpy as np
    from gymnasium.vector import AsyncVectorEnv, AutoresetMode

    size = 5
    if shield_mode != "no" or alpha_eval != 1.0 or len(seeds) % size:
        raise ValueError("并行验证仅用于无掩码、按期望回报选择动作的 T3-iqn")
    returns, crashes = np.empty(len(seeds)), np.empty(len(seeds))
    with closing(AsyncVectorEnv([lambda: deepcopy(env)] * size, context="fork",
                                autoreset_mode=AutoresetMode.SAME_STEP)) as vec:
        for start in range(0, len(seeds), size):
            obs, _ = vec.reset(seed=seeds[start:start + size])
            active = np.ones(size, dtype=bool)
            for _ in range(40):
                # 单样本推理与 rollout_episode 一致。已完成的槽位不再调用策略。
                actions = np.ones(size, dtype=int)
                for i in np.flatnonzero(active):
                    acts, _, _ = agent.select_actions(obs[i:i + 1], epsilon=0.0, alpha_eval=alpha_eval)
                    actions[i] = acts[0]
                obs, _, terminated, truncated, info = vec.step(actions)
                for i in np.flatnonzero(active & (terminated | truncated)):
                    metrics = info["final_info"]["episode_metrics"]
                    returns[start + i] = metrics["cumulative_return"][i]
                    crashes[start + i] = metrics["crash_rate_pct"][i]
                    active[i] = False
                if not active.any():
                    break
            if active.any():
                raise RuntimeError("验证回合超过 40 步")
    return dict(mean_return=float(returns.mean()), std_return=float(returns.std()),
                mean_crash_rate_pct=float(crashes.mean()), returns=returns.tolist())


@contextmanager
def directory_lock(directory, *, wait=True):
    """不同种子只在合并清单时互斥。退出后操作系统释放目录锁。"""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield
    finally:
        os.close(fd)


def checked_entry(task, summary):
    seed = task["seed"]
    if (summary["status"] != "ok" or any(summary[k] != task[k] for k in
            ("group_id", "seed", "num_envs", "total_timesteps")) or summary["train_shield"]
            or summary["initial_reset_seed"] != training_reset_seed(seed, N_ENVS)
            or summary["gradient_updates"] != 15000 or summary["final_step"] != 30000):
        raise ValueError(f"训练种子 {seed} 的训练设置或步数不符")
    log = Path(task["log_dir"]) / f"{GROUP}_seed{seed}.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    if [r["step"] for r in rows] != list(range(3000, 30001, 3000)) or any(
            r["updates"] * 2 != r["step"] or r["buffer_size"] != r["step"]
            or not math.isfinite(r["validation_mean_return"]) for r in rows):
        raise ValueError(f"训练种子 {seed} 的训练日志有误")
    best = max(rows, key=lambda r: r["validation_mean_return"])
    folder = Path(task["checkpoint_dir"])
    checkpoint = folder / f"ckpt_{best['step']:06d}.pt"
    if (summary["best_step"] != best["step"] or summary["best_validation_return"] != best["validation_mean_return"]
            or summary["final_validation_return"] != rows[-1]["validation_mean_return"]
            or summary["best_checkpoint"] != checkpoint.relative_to(ROOT).as_posix()
            or summary["final_checkpoint"] != (folder / "final_030000.pt").relative_to(ROOT).as_posix()):
        raise ValueError(f"训练种子 {seed} 的模型与验证记录不符")
    return dict(summary, validation_seeds=task["validation_seeds"],
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())


def entries():
    records = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    data = {r["seed"]: r for r in records}
    if len(data) != len(records) or not data.keys() <= set(SEEDS) or any(r["group_id"] != GROUP for r in records):
        raise ValueError("复核清单中有重复或无关的训练记录")
    return data


def publish(entry):
    with directory_lock(OUTPUT):
        records = entries()
        seed = entry["seed"]
        if seed in records:
            if records[seed] != entry:
                raise ValueError(f"训练种子 {seed} 的记录与现有清单不一致")
            return
        records[seed] = entry
        temp = MANIFEST.with_suffix(".json.tmp")
        temp.write_text(json.dumps([records[k] for k in sorted(records)], indent=2,
                                   ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(MANIFEST)


class LocalState:
    """仅用于本机私有临时目录中的断点。不得载入他人提供的 pickle。"""
    def __init__(self, folder, task):
        from configs.exp_registry import TRAIN_GROUPS
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
            raise ValueError("请为恢复文件指定仅本人可访问的临时目录")
        self.path = folder / f"iqn_seed{task['seed']}.pkl"
        self.signature = (task, TRAIN_GROUPS[GROUP], TRAIN_HYPERPARAMS)

    def save(self, vec, log, state):
        import numpy as np
        import torch

        streams = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        temp = self.path.with_suffix(".tmp")
        with temp.open("wb") as out:
            pickle.dump((self.signature, vec.call("__getstate__"), log.read_bytes(), streams, state),
                        out, protocol=5)
        temp.replace(self.path)

    def restore(self, vec, log):
        import numpy as np
        import torch

        if not self.path.exists():
            return None
        with self.path.open("rb") as src:
            signature, envs, history, streams, state = pickle.load(src)
        if signature != self.signature:
            raise ValueError("恢复文件与当前训练配置不符")
        vec.set_attr("__dict__", envs)
        log.write_bytes(history)
        random.setstate(streams[0])
        np.random.set_state(streams[1])
        torch.set_rng_state(streams[2])
        return state


def train_seed(seed, serial=False, state_dir=None):
    from scripts import train

    task = task_for(seed)
    recovery = LocalState(state_dir, task) if state_dir else None
    directory = Path(task["checkpoint_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    with directory_lock(directory, wait=False):
        status = directory / "run_summary.json"
        try:
            summary = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
        except json.JSONDecodeError:
            summary = {}  # 进程可能在写入摘要时中断。
        if summary.get("status") != "ok":
            if seed in entries():
                raise ValueError(f"种子 {seed} 已在复核清单中，缺少完整的训练摘要")
            # 原训练检查点未保存优化器和经验回放。留存中断记录，按原种子重新训练。
            log = Path(task["log_dir"]) / f"{GROUP}_seed{seed}.jsonl"
            partial = [p for p in (log, status, *directory.glob("*.pt")) if p.exists()]
            if partial and not (recovery and recovery.path.exists()):
                archive = OUTPUT / "interrupted" / f"seed{seed}_{time.time_ns()}"
                archive.mkdir(parents=True)
                for path in partial:
                    path.rename(archive / path.name)
            print(f"开始训练种子 {seed}，共 30,000 个环境步。", flush=True)
            summary = train.run_one(task, validate=train.validate_agent if serial else validate_parallel,
                                    recovery=recovery)
            if summary.get("status") != "ok":
                raise RuntimeError(f"训练种子 {seed} 未完成，{summary.get('error')}")
        entry = checked_entry(task, summary)
        publish(entry)
        if recovery:
            recovery.path.unlink(missing_ok=True)
        return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS, help="依次训练指定种子")
    parser.add_argument("--serial-validation", action="store_true", help="使用原训练入口的串行验证")
    parser.add_argument("--verify-only", action="store_true", help="只核对训练清单、日志和所选权重")
    parser.add_argument("--state-dir", type=Path, help="每 600 步保存并恢复本机私有目录中的临时训练状态")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("训练种子重复")
    if not args.verify_only:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
    for seed in args.seeds:
        if args.verify_only:
            item = entries().get(seed)
            if not item or checked_entry(task_for(seed), item) != item:
                raise ValueError(f"种子 {seed} 的记录缺失或校验失败")
        else:
            item = train_seed(seed, args.serial_validation, args.state_dir)
        print(f"训练种子 {seed} 已核对，选用第 {item['best_step']:,} 步的模型。", flush=True)


if __name__ == "__main__":
    main()
