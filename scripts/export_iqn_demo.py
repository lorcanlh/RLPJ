"""Export the IQN online network and observed states, plus a PyTorch test oracle.

The browser recomputes action scores; the oracle is used only by the test.
Run from pj with PYTHONPATH=. after training T3-stoch-iqn and exporting the HUD.
"""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from scripts.render_demo import make_demo_env, make_agent

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SLIDES = ROOT / "slides"


def main():
    torch.set_num_threads(1)
    group = "T3-stoch-iqn"
    manifest = json.loads((RESULTS / "checkpoint_manifest.json").read_text())
    entry = next(x for x in manifest if x["group_id"] == group and x["seed"] == 0)
    model = make_agent(group, 0, entry["best_checkpoint"], entry["alpha_train"])
    data = json.loads((RESULTS / "hud_data.json").read_text())["alphacontrol"]
    env = make_demo_env(data["eval_env"], group)
    states = []
    try:
        obs, _ = env.reset(seed=data["episode_seed"])
        for pair in data["frames"]:
            states.append(obs.copy())
            obs, _, done, truncated, _ = env.step(pair[0]["action"])
            if done or truncated:
                break
    finally:
        env.close()
    assert len(states) == len(data["frames"]) == 40
    obs = np.stack(states).astype("<f4")
    # Evaluate all selectable (state, alpha) pairs with the original network.
    oracle = np.stack([model.q_values(obs, i / 100) for i in range(10, 101)])
    np.testing.assert_allclose(oracle[-1], [pair[0]["q"] for pair in data["frames"]], atol=0.00055)
    np.testing.assert_allclose(oracle[0, 1], data["frames"][1][1]["q"], atol=0.00055)
    weights = {k: base64.b64encode(v.detach().cpu().numpy().astype("<f4").tobytes()).decode()
               for k, v in model.online.state_dict().items()}
    payload = dict(weights=weights, obs=obs.reshape(40, -1).tolist(),
                   episode=data["episode_seed"], step=entry["best_step"], group=group)
    (SLIDES / "iqn_weights.js").write_text(
        "window.IQN_DEMO=" + json.dumps(payload, separators=(",", ":")) + ";\n")
    np.savez_compressed(RESULTS / "controls/iqn_demo_reference.npz", q=oracle)
    print("verified", oracle.shape, "step 2 switches:")
    last = None
    for a, row in enumerate(oracle[:, 1], 10):
        if last != row.argmax():
            print(a / 100, row)
            last = row.argmax()


if __name__ == "__main__":
    main()
