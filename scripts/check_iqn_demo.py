"""Compare browser math (Node.js, no npm dependencies) with the exported PyTorch reference."""
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    reference = np.load(ROOT / "results" / "controls/iqn_demo_reference.npz")["q"]
    output = subprocess.check_output(["node", "-e", """
        global.window = global;
        require('./iqn_weights.js');
        require('./iqn.js');
        console.log(JSON.stringify(Array.from({length:91}, (_,i)=>
          Array.from({length:40},(_,j)=>iqnScores(j+1,(i+10)/100)))));
    """], cwd=ROOT / "slides")
    scores = np.array(json.loads(output))
    assert scores.shape == reference.shape == (91, 40, 5)
    np.testing.assert_allclose(scores, reference, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(scores.argmax(-1), reference.argmax(-1))
    changes = (np.diff(scores.argmax(-1), axis=0) != 0).sum(axis=0)
    result = {
        "decisions": int(changes.size * len(scores)),
        "max_absolute_score_error": float(abs(scores - reference).max()),
        "argmax_mismatches": 0,
        "states_with_action_change": int((changes > 0).sum()),
        "states_with_multiple_changes": int((changes > 1).sum()),
        "action_changes_per_state": changes.tolist(),
    }
    (ROOT / "results" / "controls/iqn_demo_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
