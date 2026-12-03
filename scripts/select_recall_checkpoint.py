"""Rank saved checkpoints by the weakest of four validation P/R values.

This reads telemetry only; curve-selected Ultralytics P/R is not fixed-confidence
quality evidence. No Test data, inference, model activation or checkpoint writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rank_rows(rows: list) -> tuple[list[dict], list[dict]]:
    if not isinstance(rows, list):
        raise ValueError("Telemetry rows must be a list")
    ranked, rejected, seen = [], [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every telemetry row must be an object")
        epoch = row.get("epoch")
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Telemetry epochs must be positive integers")
        if epoch in seen:
            raise ValueError(f"Duplicate telemetry epoch: {epoch}")
        seen.add(epoch)
        per_class, values, rates = row.get("perClass"), [], {}
        error = None
        for name in ("hat", "person"):
            item = per_class.get(name) if isinstance(per_class, dict) else None
            rates[name] = {}
            for metric in ("precision", "recall"):
                value = item.get(metric) if isinstance(item, dict) else None
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or not 0 <= value <= 1):
                    error = f"Missing or invalid {name}.{metric}"
                    break
                rates[name][metric] = float(value)
                values.append(float(value))
            if error:
                break
        if error:
            rejected.append({"epoch": epoch, "reason": error})
            continue
        ranked.append({
            "epoch": epoch,
            "checkpointFile": f"epoch{epoch - 1}.pt",
            "minPerClassPrecisionRecall": min(values),
            "meanPerClassPrecisionRecall": sum(values) / 4,
            "perClass": rates,
        })
    ranked.sort(key=lambda row: (-row["minPerClassPrecisionRecall"],
                                -row["meanPerClassPrecisionRecall"], row["epoch"]))
    return ranked, rejected


def build_report(run_dir: Path) -> dict:
    run_dir = run_dir.resolve(strict=True)
    telemetry = run_dir / "epoch-metrics.json"
    weights = run_dir / "weights"
    if not telemetry.is_file() or not weights.is_dir():
        raise FileNotFoundError("Run requires epoch-metrics.json and weights directory")
    raw = telemetry.read_bytes()
    source = json.loads(raw)
    if not isinstance(source, dict) or source.get("version") != 1:
        raise ValueError("Expected telemetry version 1 object")
    ranked, rejected = rank_rows(source.get("rows"))
    if not ranked:
        raise ValueError("No valid per-class validation rows")
    for row in ranked:
        checkpoint = weights / row["checkpointFile"]
        if checkpoint.resolve().parent != weights.resolve() or not checkpoint.is_file():
            raise FileNotFoundError(f"Missing or unsafe epoch checkpoint: {checkpoint.name}")
    selected = ranked[0]
    checkpoint = weights / selected["checkpointFile"]
    checkpoint_sha = sha256_file(checkpoint)
    if telemetry.read_bytes() != raw or sha256_file(checkpoint) != checkpoint_sha:
        raise RuntimeError("Source changed during selection; retry with a stable snapshot")
    return {
        "status": "NOT_ACCEPTED",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "scope": "Validation telemetry checkpoint selection only; no inference or activation",
        "selectionMethod": "max-min-four-pr_then-mean-four-pr_then-earlier-epoch",
        "runDir": str(run_dir),
        "telemetrySha256": hashlib.sha256(raw).hexdigest(),
        "selected": {**selected, "checkpoint": str(checkpoint),
                     "checkpointSha256": checkpoint_sha},
        "ranked": ranked,
        "rejected": rejected,
        "limitations": [
            "P/R are Ultralytics validation summaries at a curve-selected operating point.",
            "They do not establish Precision/Recall at the user-selected confidence.",
            "Zero-based checkpoint filename must also match checkpoint epoch metadata.",
            "Missing future epoch rows are not evidence of completed training.",
        ],
        "pendingEvidence": ["frozen Val/Test at an explicit protocol and confidence",
                            "small/distant head localization and joint class metrics",
                            "old and new difficult HTTP/web cases", "latency p50/p95"],
        "activeModelChanged": False,
    }


def write_report(run_dir: Path, output: Path) -> dict:
    run_dir, output = run_dir.resolve(strict=True), output.resolve()
    if output == run_dir or run_dir in output.parents:
        raise ValueError("Output must be outside the run directory")
    if output.exists():
        raise FileExistsError(output)
    report = build_report(run_dir)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    # Exclusive creation protects a concurrently created report from overwrite.
    with output.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = write_report(args.run_dir, args.output)
    print(json.dumps({"output": str(args.output), "selected": report["selected"],
                      "status": report["status"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
