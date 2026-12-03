"""Run real HTTP baseline and fixed-tile candidate without editing production files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from scripts.evaluate_smallhead_hard_cases import ROOT, run_http


def run(output: Path, guard="on"):
    registry = json.loads((ROOT / "backend/models/active.json").read_text(encoding="utf-8"))
    weights = ROOT / registry["models"]["yolo11"]["weights"]
    annotations = ROOT / "docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json"
    real_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        # Only the candidate-owned service gets a different ASGI factory. Model
        # inference, semantic checks, HTTP requests and scoring are all real.
        env = kwargs.get("env", {})
        checkpoint = Path(env.get("SHWD_YOLO11_WEIGHTS", ""))
        command = list(command)
        if checkpoint.parent.name == "fixed_tiles":
            index = command.index("backend.app:app")
            command[index] = "scripts.serve_fixed_tile_probe:create_app"
            command.append("--factory")
        return real_popen(command, *args, **kwargs)

    with patch("scripts.evaluate_smallhead_hard_cases.subprocess.Popen", side_effect=launch):
        return run_http({"baseline": weights, "fixed_tiles": weights}, annotations,
                        output.resolve(), "0", {"SHWD_AMBIGUOUS_HAT_GUARD": guard})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guard", choices=("on", "off"), default="on")
    args = parser.parse_args()
    run(args.output, args.guard)
