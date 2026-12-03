"""Choose a non-regressing Val operating point for a frozen head/background gate."""
import argparse
import copy
import json
from pathlib import Path

import torch

from backend.supervised_head import predict_prob
from scripts.train_head_presence_gate import gate_metrics
from scripts.train_supervised_head import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    profile = json.loads((args.directory / "head-presence.json").read_text())
    features = torch.load(args.directory / "features.pt", weights_only=True)
    labels = features["labels"]["val"]
    probabilities = torch.tensor(predict_prob(features["features"]["val"], profile["coefficients"], profile["bias"]))
    candidates = []
    for threshold in [i/1000 for i in range(1, 1000)]:
        metrics = gate_metrics(labels, probabilities >= threshold)
        recall, rejection = metrics["headRecall"], metrics["backgroundRejection"]
        if recall < profile["legacyVal"]["headRecall"] or rejection < profile["legacyVal"]["backgroundRejection"]:
            continue
        score = 2*recall*rejection/(recall+rejection)
        candidates.append((score, recall, threshold, metrics))
    if not candidates:
        raise ValueError("No Val operating point improves both head recall and background rejection")
    _, _, threshold, metrics = max(candidates, key=lambda row: row[:3])
    balanced = copy.deepcopy(profile)
    balanced.update(threshold=threshold, candidateVal=metrics, eligible=True,
                    selection="maximum harmonic mean of head recall and background rejection subject to neither regressing from legacy on Val",
                    target98Met=metrics["headRecall"] >= .98,
                    scope="Frozen Train model; Val operating point only. Not independent Test or full detector metrics.")
    atomic_json(args.directory / "head-presence-balanced.json", balanced)
    print(json.dumps({k: v for k, v in balanced.items() if k != "coefficients"}, indent=2))


if __name__ == "__main__":
    main()
