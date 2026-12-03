"""Measure an isolated guard candidate on frozen old/new development scenes."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from scripts.evaluate_smallhead_hard_cases import ROOT, run_http
from scripts.render_smallhead_expansion_review import sha


def run(output: Path):
    registry = json.loads((ROOT / "backend/models/active.json").read_text(encoding="utf-8"))
    weights = ROOT / registry["models"]["yolo11"]["weights"]
    if sha(weights) != registry["models"]["yolo11"]["sha256"]:
        raise ValueError("Checkpoint differs from active registry")
    old_path = ROOT / "docs/model-quality/expanded-hard-construction-20261105/audited-regions-with-dimensions-20261105.json"
    new_path = ROOT / "docs/model-quality/p2-extra-scenes-20261110/reviewed-regions.json"
    if output.exists():
        raise FileExistsError(output)
    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must stay in project")
    output.mkdir()
    cases = json.loads(old_path.read_text(encoding="utf-8"))["cases"]
    extra = json.loads(new_path.read_text(encoding="utf-8"))["cases"]
    if set(cases) & set(extra):
        raise ValueError("Duplicate scene keys")
    cases.update(extra)
    annotations = output / "regions.json"
    annotations.write_text(json.dumps({"sourceHashes": {str(p): sha(p) for p in (old_path, new_path)},
                                       "scope": "Reused partial development regions. Not global P/R or independent Test.",
                                       "cases": cases}, indent=2), encoding="utf-8")
    real_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        checkpoint = Path(kwargs.get("env", {}).get("SHWD_YOLO11_WEIGHTS", ""))
        command = list(command)
        if checkpoint.parent.name == "calibrated_guard":
            command[command.index("backend.app:app")] = "scripts.serve_calibrated_small_guard_probe:create_app"
            command.append("--factory")
        return real_popen(command, *args, **kwargs)

    with patch("scripts.evaluate_smallhead_hard_cases.subprocess.Popen", side_effect=launch):
        return run_http({"baseline": weights, "calibrated_guard": weights}, annotations,
                        output / "http", "0", {"SHWD_AMBIGUOUS_HAT_GUARD": "on"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
