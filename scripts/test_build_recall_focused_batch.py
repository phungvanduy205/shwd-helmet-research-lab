from __future__ import annotations

from build_recall_focused_batch import select_records


def record(index: int, kind: str) -> dict:
    class_id = 0 if kind != "person_only" else 1
    return {
        "id": f"id-{kind}-{index}",
        "source_group": f"group-{kind}-{index}",
        "mapped_boxes": [{"class_id": class_id, "bbox": [0.5, 0.5, 0.1, 0.1], "name": "hat"}],
        "hat_count": 1 if kind != "person_only" else 0,
        "person_count": 1 if kind != "hat_only" else 0,
    }


def main() -> None:
    records = [record(i, kind) for kind in ("hat_only", "person_only", "mixed") for i in range(500)]
    selected = select_records(records, 1000, 42)
    assert len(selected) == 1000
    assert sum(item["project_split"] == "train" for item in selected) == 700
    assert sum(item["project_split"] == "val" for item in selected) == 150
    assert sum(item["project_split"] == "test" for item in selected) == 150
    assert len({item["source_group"] for item in selected}) == 1000
    assert all(item["status"] == "REVIEW_REQUIRED" and not item["accepted"] and not item["imported"] for item in selected)
    print("PASS: shortlist selection invariants")


if __name__ == "__main__":
    main()
