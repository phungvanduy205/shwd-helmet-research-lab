"""Validation module for reviewed dataset catalog (v7/v8+ multi-batch)."""
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Union

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_SPLITS = {"train", "val", "test"}
STATS_SPLITS = {"train", "val", "test", "combined"}
STATS_FIELDS = (
    "images",
    "hat_objects",
    "person_objects",
    "total_objects",
    "images_with_hat",
    "images_with_person",
    "empty_images",
)


def validate_reviewed_catalog(root: Union[Path, str]) -> bool:
    """Validate completeness, integrity, and strict contracts of reviewed dataset catalog."""
    try:
        root_dir = Path(root)
        if not root_dir.is_dir():
            return False

        files = {
            "manifest": root_dir / "manifest.json",
            "summary": root_dir / "summary.json",
            "audit": root_dir / "audit.json",
            "meta": root_dir / "metadata.json",
            "split_csv": root_dir / "reports" / "split_manifest.csv",
            "inv_csv": root_dir / "reports" / "image_inventory.csv",
        }
        if any(not p.is_file() for p in files.values()):
            return False

        raw_manifest = files["manifest"].read_bytes()
        manifest_sha = hashlib.sha256(raw_manifest).hexdigest().lower()
        manifest = json.loads(raw_manifest.decode("utf-8"))
        if not isinstance(manifest, list):
            return False

        summary = json.loads(files["summary"].read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or summary.get("complete") is not True:
            return False

        total = summary.get("totalImages")
        if type(total) is not int or total <= 0 or total % 20 != 0 or total != len(manifest):
            return False

        exp_train, exp_val, exp_test = total * 14 // 20, total * 3 // 20, total * 3 // 20
        sc = summary.get("counts")
        if not isinstance(sc, dict) or set(sc.keys()) != {"train", "val", "test"}:
            return False
        if type(sc.get("train")) is not int or type(sc.get("val")) is not int or type(sc.get("test")) is not int:
            return False
        if (sc["train"], sc["val"], sc["test"]) != (exp_train, exp_val, exp_test):
            return False

        base_sha = summary.get("baseManifestSha")
        rev_sha = summary.get("reviewedSha")
        if not (isinstance(base_sha, str) and HEX64_RE.fullmatch(base_sha)):
            return False
        if not (isinstance(rev_sha, str) and HEX64_RE.fullmatch(rev_sha)):
            return False
        if summary.get("manifestSha") != manifest_sha:
            return False

        base_img = summary.get("baseImages")
        added_img = summary.get("addedImages")
        if type(base_img) is not int or base_img <= 0 or type(added_img) is not int or added_img <= 0:
            return False
        if base_img + added_img != total:
            return False

        has_reviewed_images = "reviewedImages" in summary
        if has_reviewed_images:
            rev_img = summary.get("reviewedImages")
            if type(rev_img) is not int or rev_img < added_img or rev_img > total:
                return False
        else:
            rev_img = added_img

        audit = json.loads(files["audit"].read_text(encoding="utf-8"))
        if not isinstance(audit, dict) or audit.get("state") != "passed":
            return False
        if audit.get("independent_copy_audit") is not True:
            return False
        if (audit.get("manifestSha"), audit.get("baseManifestSha"), audit.get("reviewedSha")) != (manifest_sha, base_sha, rev_sha):
            return False
        if "reviewedImages" in audit:
            aud_rev = audit.get("reviewedImages")
            if type(aud_rev) is not int or aud_rev != rev_img:
                return False

        meta = json.loads(files["meta"].read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("manifestSha") != manifest_sha:
            return False
        mapping = meta.get("mapping")
        if not isinstance(mapping, dict):
            return False
        m0 = mapping.get("0") if "0" in mapping else mapping.get(0)
        m1 = mapping.get("1") if "1" in mapping else mapping.get(1)
        if m0 != "hat" or m1 != "person":
            return False

        m_stats = meta.get("statistics")
        if not isinstance(m_stats, list) or len(m_stats) != len(STATS_SPLITS):
            return False

        seen_stat_splits = set()
        m_stats_by_split = {}
        for row in m_stats:
            if not isinstance(row, dict):
                return False
            sp = row.get("split")
            if sp not in STATS_SPLITS or sp in seen_stat_splits:
                return False
            seen_stat_splits.add(sp)
            for fld in STATS_FIELDS:
                val = row.get(fld)
                if type(val) is not int or val < 0:
                    return False
            m_stats_by_split[sp] = row

        if seen_stat_splits != STATS_SPLITS:
            return False

        seen_ids = set()
        split_counts = {"train": 0, "val": 0, "test": 0}
        group_splits = {}
        reviewed_count = 0

        computed_stats = {
            sp: {f: 0 for f in STATS_FIELDS}
            for sp in STATS_SPLITS
        }

        for r in manifest:
            if not isinstance(r, dict):
                return False
            rid = r.get("id")
            if not isinstance(rid, str) or not SAFE_ID_RE.fullmatch(rid) or rid in {".", ".."}:
                return False
            if rid in seen_ids:
                return False
            seen_ids.add(rid)

            split = r.get("split")
            if split not in ALLOWED_SPLITS:
                return False
            split_counts[split] += 1

            w = r.get("width")
            h = r.get("height")
            if type(w) is not int or w <= 0 or type(h) is not int or h <= 0:
                return False

            cc = r.get("class_counts")
            if not isinstance(cc, dict):
                return False
            if "0" not in cc and 0 not in cc:
                return False
            if "1" not in cc and 1 not in cc:
                return False
            c0 = cc.get("0") if "0" in cc else cc.get(0)
            c1 = cc.get("1") if "1" in cc else cc.get(1)
            if type(c0) is not int or c0 < 0 or type(c1) is not int or c1 < 0:
                return False
            for k, v in cc.items():
                if type(v) is not int or v < 0:
                    return False

            tot_objs = c0 + c1
            has_hat = 1 if c0 > 0 else 0
            has_person = 1 if c1 > 0 else 0
            is_empty = 1 if (c0 == 0 and c1 == 0) else 0

            for target in (split, "combined"):
                cs = computed_stats[target]
                cs["images"] += 1
                cs["hat_objects"] += c0
                cs["person_objects"] += c1
                cs["total_objects"] += tot_objs
                cs["images_with_hat"] += has_hat
                cs["images_with_person"] += has_person
                cs["empty_images"] += is_empty

            img = r.get("image") or r.get("image_path")
            if not isinstance(img, str) or "\\" in img or img.startswith("/"):
                return False
            img_parts = img.split("/")
            if len(img_parts) != 3 or img_parts[0] != "images" or img_parts[1] != split:
                return False
            dot_idx = img_parts[2].rfind(".")
            if dot_idx == -1:
                return False
            name, ext = img_parts[2][:dot_idx], img_parts[2][dot_idx:]
            if name != rid or ext.lower() not in ALLOWED_EXTS:
                return False
            if not (root_dir / img).is_file():
                return False

            lbl = r.get("label") or r.get("label_path")
            if not isinstance(lbl, str) or "\\" in lbl or lbl.startswith("/"):
                return False
            if lbl.split("/") != ["labels", split, f"{rid}.txt"]:
                return False
            if not (root_dir / lbl).is_file():
                return False

            if r.get("synthetic") is True and split != "train":
                return False

            grp = r.get("group")
            if grp is not None and str(grp).strip() != "":
                grp_key = str(grp)
                if grp_key in group_splits and group_splits[grp_key] != split:
                    return False
                group_splits[grp_key] = split

            if r.get("visual_review_passed") is True:
                reviewed_count += 1
                if not (r.get("accepted") is True and r.get("annotation_review_passed") is True and
                        r.get("duplicate_review_passed") is True and r.get("construction_scene") is True):
                    return False
                if r.get("reviewer") != "coordinator_visual_review":
                    return False
                prov = r.get("provenance") if isinstance(r.get("provenance"), dict) else {}
                src = r.get("source_url") or prov.get("source_url")
                lic = r.get("license") or prov.get("license")
                notes = r.get("review_notes")
                if not (isinstance(src, str) and src.strip() and isinstance(lic, str) and lic.strip()):
                    return False
                if not (isinstance(notes, str) and notes.strip()):
                    return False

        if (split_counts["train"], split_counts["val"], split_counts["test"]) != (exp_train, exp_val, exp_test):
            return False
        if reviewed_count != rev_img:
            return False

        for sp in STATS_SPLITS:
            row = m_stats_by_split[sp]
            exp_s = computed_stats[sp]
            for fld in STATS_FIELDS:
                if row[fld] != exp_s[fld]:
                    return False

        with open(files["split_csv"], "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        hdr = [c.strip().lower() for c in rows[0]] if rows else []
        split_rows = rows[1:] if hdr and hdr[0] in ("id", "image_id") else rows
        if len(split_rows) != len(manifest):
            return False
        seen_split_ids = set()
        for m_rec, crow in zip(manifest, split_rows):
            if len(crow) < 4:
                return False
            cid, csplit, cimg, clbl = crow[0].strip(), crow[1].strip(), crow[2].strip(), crow[3].strip()
            if cid in seen_split_ids:
                return False
            seen_split_ids.add(cid)
            m_img = m_rec.get("image") or m_rec.get("image_path")
            m_lbl = m_rec.get("label") or m_rec.get("label_path")
            if (cid, csplit, cimg, clbl) != (m_rec["id"], m_rec["split"], m_img, m_lbl):
                return False

        with open(files["inv_csv"], "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        hdr = [c.strip().lower() for c in rows[0]] if rows else []
        inv_rows = rows[1:] if hdr and hdr[0] in ("id", "image_id") else rows
        if len(inv_rows) != len(manifest):
            return False
        for m_rec, crow in zip(manifest, inv_rows):
            if len(crow) < 5:
                return False
            cid = crow[0].strip()
            cw, ch, cc0, cc1 = int(crow[1].strip()), int(crow[2].strip()), int(crow[3].strip()), int(crow[4].strip())
            mw, mh = m_rec["width"], m_rec["height"]
            cc = m_rec["class_counts"]
            mc0 = cc.get("0") if "0" in cc else cc.get(0)
            mc1 = cc.get("1") if "1" in cc else cc.get(1)
            if (cid, cw, ch, cc0, cc1) != (m_rec["id"], mw, mh, mc0, mc1):
                return False

        return True
    except Exception:
        return False
