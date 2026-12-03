"""Repeatable offline TRAIN/VAL experiment on existing CLIP feature caches."""
from __future__ import annotations

import argparse, copy, hashlib, json, os, sys
from pathlib import Path
from typing import Any
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.supervised_head import compute_binary_metrics, predict_prob, validate_head_params
from scripts.train_supervised_head import train_logistic_head


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(65536):
            h.update(c)
    return h.hexdigest()


def atomic_save_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def get_probs(features: torch.Tensor, weights: list[float], bias: float) -> torch.Tensor:
    out = torch.tensor(predict_prob(features, weights, bias), dtype=torch.float32).view(-1)
    if out.shape[0] != features.shape[0] or not torch.isfinite(out).all():
        raise ValueError("Invalid prediction probabilities")
    return out


def validate_tensors(x: torch.Tensor, y: torch.Tensor, rows: int, name: str) -> torch.Tensor:
    if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
        raise TypeError(f"{name}: features and labels must be torch.Tensor")
    if x.ndim != 2 or x.shape[1] != 512 or not torch.isfinite(x).all():
        raise ValueError(f"{name}: invalid features Nx512 finite check failed, shape={x.shape}")
    y = y.view(-1)
    if not torch.isfinite(y).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError(f"{name}: labels must strictly contain only 0 and 1")
    y = y.long()
    if y.shape[0] != x.shape[0] or x.shape[0] != rows:
        raise ValueError(f"{name}: row count mismatch expected {rows}, got x={x.shape[0]} y={y.shape[0]}")
    if not set(y.unique().tolist()).issubset({0, 1}):
        raise ValueError(f"{name}: labels must strictly contain only 0 and 1")
    return y


def calc_rates(y: torch.Tensor, pred: torch.Tensor, with_bm: bool = False) -> dict[str, Any]:
    tp, fp = int(((y == 0) & (pred == 0)).sum()), int(((y == 1) & (pred == 0)).sum())
    tn, fn = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 1)).sum())
    hh_p = (tp / (tp + fp)) if (tp + fp) > 0 else None
    hh_r = (tp / (tp + fn)) if (tp + fn) > 0 else None
    nh_p = (tn / (tn + fn)) if (tn + fn) > 0 else None
    nh_r = (tn / (tn + fp)) if (tn + fp) > 0 else None
    hh_f1 = (2 * hh_p * hh_r / (hh_p + hh_r)) if (hh_p and hh_r and (hh_p + hh_r) > 0) else 0.0
    nh_f1 = (2 * nh_p * nh_r / (nh_p + nh_r)) if (nh_p and nh_r and (nh_p + nh_r) > 0) else 0.0
    res: dict[str, Any] = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "hh_precision": hh_p, "hh_recall": hh_r, "nonhh_precision": nh_p, "nonhh_recall": nh_r,
        "macro_f1": (hh_f1 + nh_f1) / 2.0,
    }
    if with_bm:
        res["binary_metrics"] = compute_binary_metrics(y.tolist(), pred.tolist())
    return res


def eval_rates_min(ro: dict[str, Any], rn: dict[str, Any]) -> tuple[float | None, bool, float]:
    rates = [ro["hh_precision"], ro["hh_recall"], ro["nonhh_precision"], ro["nonhh_recall"],
             rn["hh_precision"], rn["hh_recall"], rn["nonhh_precision"], rn["nonhh_recall"]]
    if any(r is None for r in rates):
        return None, False, (ro["macro_f1"] + rn["macro_f1"]) / 2.0
    m_rate = min(rates)
    return m_rate, (m_rate >= 0.93), (ro["macro_f1"] + rn["macro_f1"]) / 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment native crop reweighting")
    parser.add_argument("--output", required=True, type=str, help="Output directory within runs/")
    parser.add_argument("--steps", default=1600, type=int, help="Training steps per candidate")
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")

    out_dir = Path(args.output).resolve()
    runs_dir = (ROOT / "runs").resolve()
    try:
        out_dir.relative_to(runs_dir)
    except ValueError:
        raise ValueError(f"--output {out_dir} must be inside {runs_dir}")
    if out_dir.exists():
        raise FileExistsError(f"Output path already exists: {out_dir}")

    torch.set_num_threads(4)
    torch.manual_seed(42)

    p_orig_tr_x = ROOT / "runs/supervised_head_v6_20261022/cache/features_train.pt"
    p_orig_tr_y = ROOT / "runs/supervised_head_v6_20261022/cache/labels_train.pt"
    p_orig_va_x = ROOT / "runs/supervised_head_v6_20261022/cache/features_val.pt"
    p_orig_va_y = ROOT / "runs/supervised_head_v6_20261022/cache/labels_val.pt"
    p_res_tr = ROOT / "runs/size_aware_head_20261029/train-resolution-features.pt"
    p_nat_tr = ROOT / "runs/native_small_head_20261029_retry1/train-native-small-features.pt"
    p_nat_va = ROOT / "runs/native_small_head_20261029_retry1/val-native-small-features.pt"
    p_head = ROOT / "runs/native_small_head_20261029_retry1/head.json"
    p_crops = ROOT / "runs/native_small_head_20261029_retry1/selected-crops.json"

    input_paths = [p_orig_tr_x, p_orig_tr_y, p_orig_va_x, p_orig_va_y, p_res_tr, p_nat_tr, p_nat_va, p_head]
    for p in input_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}")

    hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in input_paths}
    source_head_hash = hashes[p_head.relative_to(ROOT).as_posix()]
    crops_hash = sha256_file(p_crops)
    hashes[p_crops.relative_to(ROOT).as_posix()] = crops_hash
    with open(p_crops, "r", encoding="utf-8") as f:
        cdata = json.load(f)
    if not isinstance(cdata, dict) or set(cdata) != {"train", "val"}:
        raise ValueError("Native crop manifest must contain exactly train and val")
    source_sets = {}
    for split, expected in (("train", 1600), ("val", 600)):
        rows = cdata[split]
        if not isinstance(rows, list) or len(rows) != expected:
            raise ValueError(f"{split}: invalid native crop manifest size")
        sources = set()
        for row in rows:
            if not isinstance(row, dict) or row.get("split") != split:
                raise ValueError(f"{split}: mismatched crop split")
            source = Path(row.get("source_image", ""))
            if source.parts[:2] != ("images", split) or ".." in source.parts:
                raise ValueError(f"{split}: invalid crop source path")
            sources.add(row["image_id"])
        source_sets[split] = sources
    if source_sets["train"] & source_sets["val"]:
        raise ValueError("Native crop sources overlap train and val")

    with open(p_head, "r", encoding="utf-8") as f:
        src_head = json.load(f)
    validate_head_params(src_head)
    if src_head.get("selected_crops_sha256") != crops_hash:
        raise ValueError("Native crop manifest does not match source head provenance")

    orig_tr_x = torch.load(p_orig_tr_x, weights_only=True, map_location="cpu")
    orig_tr_y = validate_tensors(orig_tr_x, torch.load(p_orig_tr_y, weights_only=True, map_location="cpu"), 6000, "orig_tr")
    orig_va_x = torch.load(p_orig_va_x, weights_only=True, map_location="cpu")
    orig_va_y = validate_tensors(orig_va_x, torch.load(p_orig_va_y, weights_only=True, map_location="cpu"), 1500, "orig_va")

    res_d = torch.load(p_res_tr, weights_only=True, map_location="cpu")
    res_x, res_y = res_d["x"], validate_tensors(res_d["x"], res_d["y"], 2000, "res_tr")
    nat_tr_d = torch.load(p_nat_tr, weights_only=True, map_location="cpu")
    nat_tr_x, nat_tr_y = nat_tr_d["x"], validate_tensors(nat_tr_d["x"], nat_tr_d["y"], 1600, "nat_tr")
    nat_va_d = torch.load(p_nat_va, weights_only=True, map_location="cpu")
    nat_va_x, nat_va_y = nat_va_d["x"], validate_tensors(nat_va_d["x"], nat_va_d["y"], 600, "nat_va")
    for split, labels in (("train", nat_tr_y), ("val", nat_va_y)):
        if [r["class_id"] for r in cdata[split]] != labels.tolist():
            raise ValueError(f"{split}: cached labels disagree with native crop manifest")

    base_thresh = float(src_head["threshold"])
    b_prob_orig = get_probs(orig_va_x, src_head["coefficients"], src_head["bias"])
    b_prob_nat = get_probs(nat_va_x, src_head["coefficients"], src_head["bias"])

    def evaluate_pair(p_orig: torch.Tensor, p_nat: torch.Tensor, thresh: float) -> dict[str, Any]:
        ro = calc_rates(orig_va_y, (p_orig < thresh).long(), with_bm=True)
        rn = calc_rates(nat_va_y, (p_nat < thresh).long(), with_bm=True)
        mr, feas, f1 = eval_rates_min(ro, rn)
        return {"threshold": thresh, "orig_val": ro, "native_val": rn, "min_rate": mr, "feasible_all_ge_93": feas, "macro_subgroup_f1": f1}

    base_cal = evaluate_pair(b_prob_orig, b_prob_nat, base_thresh)
    base_floor = evaluate_pair(b_prob_orig, b_prob_nat, 0.68)
    print(f"[baseline] calibrated @ {base_thresh:.3f}: min_rate={base_cal['min_rate']} feas={base_cal['feasible_all_ge_93']}")
    print(f"[baseline] serving floor @ 0.680: min_rate={base_floor['min_rate']} feas={base_floor['feasible_all_ge_93']}")

    threshold_grid = [round(0.10 + i * 0.005, 4) for i in range(161)]
    baseline_optimized = max(
        (evaluate_pair(b_prob_orig, b_prob_nat, t) for t in threshold_grid),
        key=lambda p: (p["feasible_all_ge_93"], p["min_rate"] if p["min_rate"] is not None else -1., p["macro_subgroup_f1"]),
    )
    candidates_results, best_cand, best_cand_key, cand_idx = [], None, (-1, -1.0, -1.0), 0

    for rep in [1, 3, 6]:
        tr_x = torch.cat([orig_tr_x, res_x] + [nat_tr_x] * rep, dim=0)
        tr_y = torch.cat([orig_tr_y, res_y] + [nat_tr_y] * rep, dim=0)
        for wd in [0.0001, 0.001]:
            cand_idx += 1
            w, b, elapsed = train_logistic_head(tr_x, tr_y, steps=args.steps, lr=0.01, weight_decay=wd, seed=42)
            c_prob_orig = get_probs(orig_va_x, w, b)
            c_prob_nat = get_probs(nat_va_x, w, b)

            best_t, best_t_key, best_t_pack = None, (-1, -1.0, -1.0), None
            for t in threshold_grid:
                ro = calc_rates(orig_va_y, (c_prob_orig < t).long(), with_bm=False)
                rn = calc_rates(nat_va_y, (c_prob_nat < t).long(), with_bm=False)
                mr, feas, f1 = eval_rates_min(ro, rn)
                t_key = (1 if feas else 0, mr if mr is not None else -1.0, f1)
                if t_key > best_t_key:
                    best_t_key, best_t, best_t_pack = t_key, t, (mr, feas, f1)

            assert best_t is not None and best_t_pack is not None
            b_mr, b_feas, b_f1 = best_t_pack
            eval_selected = evaluate_pair(c_prob_orig, c_prob_nat, best_t)
            eval_floor = evaluate_pair(c_prob_orig, c_prob_nat, 0.68)

            c_info = {
                "candidate_index": cand_idx, "repeat_weight": rep, "weight_decay": wd,
                "train_rows": tr_x.shape[0], "elapsed_sec": round(elapsed, 2),
                "best_threshold": best_t, "min_rate": b_mr, "feasible": b_feas, "macro_subgroup_f1": b_f1,
                "coefficients": w, "bias": b,
                "subgroups": {"at_selected_threshold": eval_selected, "at_serving_floor": eval_floor},
            }
            candidates_results.append(c_info)
            mr_disp = f"{b_mr:.4f}" if b_mr is not None else "None"
            print(f"[cand {cand_idx}/6] rep={rep} wd={wd} -> best_t={best_t:.3f} min_r={mr_disp} feas={b_feas} f1={b_f1:.4f}")
            if best_t_key > best_cand_key:
                best_cand_key, best_cand = best_t_key, c_info

    assert best_cand is not None
    identical_weights = (best_cand["coefficients"] == src_head["coefficients"] and best_cand["bias"] == src_head["bias"])
    out_dir.mkdir(parents=True, exist_ok=False)

    new_head = copy.deepcopy(src_head)
    new_head["coefficients"], new_head["bias"], new_head["threshold"] = best_cand["coefficients"], best_cand["bias"], best_cand["best_threshold"]
    new_head["threshold_feasible"] = best_cand["feasible"]
    new_head["threshold_gate"] = "minimum-of-eight-class-rates-on-original-and-native-val-ge-0.93"
    new_head["provenance"] = {
        "experiment": "native_crop_reweighting", "repeat_weight": best_cand["repeat_weight"],
        "weight_decay": best_cand["weight_decay"], "steps": args.steps, "lr": 0.01, "seed": 42,
        "source_head_sha256": source_head_hash, "min_subgroup_rate": best_cand["min_rate"],
        "feasible_all_ge_93": best_cand["feasible"],
    }
    validate_head_params(new_head)
    atomic_save_json(out_dir / "head.json", new_head)

    metrics_cand = [{k: v for k, v in c.items() if k not in ("coefficients", "bias")} for c in candidates_results]
    metrics = {
        "scope": "Validation crop experiment, not detector mAP or independent Test",
        "selected_criterion": "Maximize minimum of 8 subgroup rates (class P and R on orig VAL and native VAL), then macro subgroup F1. Thresholds with all 8 >= 0.93 preferred.",
        "selected_weights_identical_to_baseline": identical_weights,
        "interpretation": "Threshold calibration only; no new learned-weight improvement" if identical_weights else "Candidate weights changed; requires full runtime evaluation",
        "feasibility": best_cand["feasible"],
        "data_hashes": hashes,
        "trained_only_replicas": {"candidate_weights": [1, 3, 6], "weight_decays": [0.0001, 0.001], "no_val_replication": True},
        "baseline": {
            "source_head_sha256": source_head_hash, "calibrated_threshold": base_thresh, "serving_floor": 0.68,
            "before": {"at_calibrated_threshold": base_cal, "at_serving_floor": base_floor},
            "at_same_val_selection_criterion": baseline_optimized,
            "after_best_candidate": {
                "candidate": f"rep{best_cand['repeat_weight']}_wd{best_cand['weight_decay']}",
                "at_selected_threshold": best_cand["subgroups"]["at_selected_threshold"],
                "at_serving_floor": best_cand["subgroups"]["at_serving_floor"],
            },
        },
        "best_candidate": {k: v for k, v in best_cand.items() if k not in ("coefficients", "bias")},
        "all_candidates": metrics_cand,
    }
    atomic_save_json(out_dir / "metrics.json", metrics)
    print(f"[done] Best candidate: rep={best_cand['repeat_weight']} wd={best_cand['weight_decay']} t={best_cand['best_threshold']:.3f} feas={best_cand['feasible']}")


if __name__ == "__main__":
    main()
