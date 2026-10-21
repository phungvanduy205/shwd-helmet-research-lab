"""Reproducible local optional semantic verifier dependencies setup and verification.

Supports:
  --check:   Inspects pinned source files, official CLIP weights at ROOT/weights/clip/ViT-B-32.pt (SHA256 & size),
             runtime imports from .runtime-verifier, and environment without downloading.
             Outputs structured JSON with valid boolean and actions list.
  --install: Explicitly downloads exact official source files pinned to revision
             d05afc436d78f1c48dc0dbf8e5980a9d471f35f6, official ViT-B/32 weights into ROOT/weights/clip/ViT-B-32.pt,
             and installs isolated pip packages into .runtime-verifier without modifying
             the base virtual environment or training packages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR_REL = Path(".runtime-verifier")
RUNTIME_DIR = ROOT / RUNTIME_DIR_REL
SOURCE_JSON_REL = RUNTIME_DIR_REL / "source.json"
SOURCE_JSON_PATH = ROOT / SOURCE_JSON_REL

# Official pinned source repository and commit revision
CANONICAL_SOURCE_REPO = "https://github.com/openai/CLIP"
CANONICAL_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"

# Bundled constants identical to canonical verified .runtime-verifier/source.json
BUNDLED_SOURCE_CONFIG: Dict[str, Any] = {
    "source_repository": CANONICAL_SOURCE_REPO,
    "revision": CANONICAL_REVISION,
    "files": [
        {
            "source": f"https://raw.githubusercontent.com/openai/CLIP/{CANONICAL_REVISION}/clip/__init__.py",
            "path": ".runtime-verifier\\clip\\__init__.py",
            "sha256": "d7930eb290ebed432116795c91473200d098451a94c0aedd4ae0f934f97955e8",
        },
        {
            "source": f"https://raw.githubusercontent.com/openai/CLIP/{CANONICAL_REVISION}/clip/clip.py",
            "path": ".runtime-verifier\\clip\\clip.py",
            "sha256": "9540f200fbf8145479fa655382a56dab048d238cc698b9cbd8df3b6d86d3f1b6",
        },
        {
            "source": f"https://raw.githubusercontent.com/openai/CLIP/{CANONICAL_REVISION}/clip/model.py",
            "path": ".runtime-verifier\\clip\\model.py",
            "sha256": "9902cbe5ee90a1da2aa3e6f043e8a23dc1f8831193b963785c9af03d5c7bef2c",
        },
        {
            "source": f"https://raw.githubusercontent.com/openai/CLIP/{CANONICAL_REVISION}/clip/simple_tokenizer.py",
            "path": ".runtime-verifier\\clip\\simple_tokenizer.py",
            "sha256": "d1b09f10ed3d1e2c343619cb98cbfacb92363dd8607526a43aa7fe2d60d15bad",
        },
        {
            "source": f"https://raw.githubusercontent.com/openai/CLIP/{CANONICAL_REVISION}/clip/bpe_simple_vocab_16e6.txt.gz",
            "path": ".runtime-verifier\\clip\\bpe_simple_vocab_16e6.txt.gz",
            "sha256": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
        },
        {
            "source": f"https://raw.githubusercontent.com/openai/CLIP/{CANONICAL_REVISION}/LICENSE",
            "path": ".runtime-verifier\\CLIP-LICENSE",
            "sha256": "987e63b32f6c89ff5160e429458a872ff048e6860b590a3912e938f9da8f14db",
        },
    ],
    "model_url": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
}

# Official CLIP ViT-B/32 weight specifications
OFFICIAL_CLIP_WEIGHT_URL = "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
OFFICIAL_CLIP_WEIGHT_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
OFFICIAL_CLIP_WEIGHT_SIZE = 353976522
PRIMARY_WEIGHT_RELPATH = Path("weights") / "clip" / "ViT-B-32.pt"

# Canonical lookup mapping normalized relative path to source URL and hex SHA-256
CANONICAL_FILE_MAP: Dict[str, Dict[str, str]] = {
    item["path"].replace("\\", "/"): {
        "source": item["source"],
        "sha256": item["sha256"].lower(),
    }
    for item in BUNDLED_SOURCE_CONFIG["files"]
}

# Exact pinned dependencies to isolate inside .runtime-verifier
PINNED_PIP_PACKAGES: List[Tuple[str, str]] = [
    ("ftfy", "6.3.1"),
    ("regex", "2026.9.29"),
    ("tqdm", "4.70.1"),
    ("wcwidth", "0.9.3"),
]


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a local file in bounded chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(64 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def replace_with_retry(source: Path, target: Path, max_attempts: int = 40, delay: float = 0.1) -> None:
    """Atomically replace target with source, retrying on transient Windows file locks."""
    for attempt in range(max_attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(delay)


def is_path_safe_target(target: Path, root: Path = ROOT) -> bool:
    """Ensure target path resolves strictly to exact PRIMARY_WEIGHT_RELPATH or inside ROOT/.runtime-verifier."""
    runtime_resolved = (root / RUNTIME_DIR_REL).resolve()
    primary_weight_resolved = (root / PRIMARY_WEIGHT_RELPATH).resolve()
    try:
        resolved = target.resolve()
        return (
            resolved == primary_weight_resolved
            or resolved == runtime_resolved
            or runtime_resolved in resolved.parents
        )
    except Exception:
        return False


def is_path_safe_under_runtime(target: Path, root: Path = ROOT) -> bool:
    """Ensure target path resolves strictly inside ROOT/.runtime-verifier to prevent path traversal."""
    runtime_resolved = (root / RUNTIME_DIR_REL).resolve()
    try:
        resolved = target.resolve()
        return resolved == runtime_resolved or runtime_resolved in resolved.parents
    except Exception:
        return False


def validate_source_manifest(content: Any) -> Tuple[bool, Optional[str]]:
    """Validate that manifest matches canonical repository, revision, model_url, and the exact set of 6 files."""
    if not isinstance(content, dict):
        return False, "Provenance manifest root must be a JSON object"
    if content.get("source_repository") != CANONICAL_SOURCE_REPO:
        return (
            False,
            f"Invalid source_repository: expected '{CANONICAL_SOURCE_REPO}', got '{content.get('source_repository')}'",
        )
    if content.get("revision") != CANONICAL_REVISION:
        return (
            False,
            f"Invalid revision: expected '{CANONICAL_REVISION}', got '{content.get('revision')}'",
        )
    if content.get("model_url") != OFFICIAL_CLIP_WEIGHT_URL:
        return (
            False,
            f"Invalid model_url: expected '{OFFICIAL_CLIP_WEIGHT_URL}', got '{content.get('model_url')}'",
        )
    files = content.get("files")
    if not isinstance(files, list):
        return False, "Provenance manifest 'files' must be a list"
    if len(files) != len(CANONICAL_FILE_MAP):
        return (
            False,
            f"Expected exactly {len(CANONICAL_FILE_MAP)} file entries in manifest, got {len(files)}",
        )

    matched_paths = set()
    for entry in files:
        if not isinstance(entry, dict):
            return False, "Each file entry in manifest must be a JSON object"
        raw_path = entry.get("path")
        if not isinstance(raw_path, str):
            return False, "File entry in manifest missing string 'path'"
        norm_path = raw_path.replace("\\", "/")
        if norm_path not in CANONICAL_FILE_MAP:
            return False, f"Unknown or unapproved path in manifest: {norm_path}"
        if norm_path in matched_paths:
            return False, f"Duplicate entry for path in manifest: {norm_path}"
        matched_paths.add(norm_path)

        expected = CANONICAL_FILE_MAP[norm_path]
        if entry.get("source") != expected["source"]:
            return (
                False,
                f"Source mismatch for {norm_path}: expected '{expected['source']}', got '{entry.get('source')}'",
            )
        if str(entry.get("sha256", "")).lower() != expected["sha256"]:
            return (
                False,
                f"SHA256 mismatch for {norm_path}: expected '{expected['sha256']}', got '{entry.get('sha256')}'",
            )

    return True, None


def load_source_config(root: Path = ROOT) -> Tuple[Dict[str, Any], bool]:
    """Load existing source.json to preserve provenance; fallback to bundled canonical constants.

    If existing source.json is invalid, raises ValueError so caller fails explicitly.
    If source.json is missing, returns (BUNDLED_SOURCE_CONFIG, False).
    If source.json exists and is valid, returns (content, True), preserving any additional metadata.
    """
    target = root / SOURCE_JSON_REL
    if not target.is_file():
        return BUNDLED_SOURCE_CONFIG, False

    try:
        content = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt JSON in provenance manifest at {target}: {exc}") from exc

    is_valid, err_msg = validate_source_manifest(content)
    if not is_valid:
        raise ValueError(f"Invalid provenance manifest at {target}: {err_msg}")

    return content, True


def ensure_runtime_sys_path(root: Path = ROOT) -> None:
    """Ensure ROOT/.runtime-verifier is prepended to sys.path for isolated imports."""
    runtime_str = str((root / RUNTIME_DIR_REL).resolve())
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)


def locate_clip_weights(root: Path = ROOT) -> Tuple[Optional[Path], Path]:
    """Check canonical path inside ROOT for the official ViT-B/32 CLIP weights."""
    primary = root / PRIMARY_WEIGHT_RELPATH
    if primary.is_file():
        return primary, primary
    return None, primary


def run_check(root: Path = ROOT) -> Dict[str, Any]:
    """Verify runtime environment offline without performing any network downloads."""
    actions: List[str] = []
    overall_valid = True

    # 1. Source JSON provenance and structure
    source_json_file = root / SOURCE_JSON_REL
    source_json_exists = source_json_file.is_file()
    manifest_error: Optional[str] = None

    if source_json_exists:
        try:
            cfg, cfg_loaded_from_disk = load_source_config(root)
        except ValueError as exc:
            cfg = BUNDLED_SOURCE_CONFIG
            cfg_loaded_from_disk = False
            manifest_error = str(exc)
    else:
        cfg = BUNDLED_SOURCE_CONFIG
        cfg_loaded_from_disk = False

    source_json_status = {
        "path": str(SOURCE_JSON_REL),
        "exists": source_json_exists,
        "valid": cfg_loaded_from_disk and (manifest_error is None),
        "revision": cfg.get("revision", CANONICAL_REVISION),
        "source_repository": cfg.get("source_repository", CANONICAL_SOURCE_REPO),
    }
    if manifest_error:
        source_json_status["error"] = manifest_error
        actions.append(f"Provenance manifest invalid: {manifest_error}")
        overall_valid = False
    elif not source_json_exists:
        actions.append(f"Generate canonical provenance manifest at {SOURCE_JSON_REL}")
        overall_valid = False

    # 2. Recorded source files verification
    files_detail: List[Dict[str, Any]] = []
    files_valid_count = 0
    recorded_files = BUNDLED_SOURCE_CONFIG["files"]

    for item in recorded_files:
        rel_str = item["path"].replace("\\", "/")
        target_path = root / Path(rel_str)
        expected_sha = item["sha256"].lower()

        if not is_path_safe_under_runtime(target_path, root):
            actions.append(f"Reject unsafe path outside .runtime-verifier: {rel_str}")
            overall_valid = False
            files_detail.append({
                "path": rel_str,
                "exists": False,
                "valid": False,
                "error": "Unsafe path",
            })
            continue

        if not target_path.is_file():
            actions.append(f"Install missing source file: {rel_str}")
            overall_valid = False
            files_detail.append({
                "path": rel_str,
                "exists": False,
                "valid": False,
                "expected_sha256": expected_sha,
            })
            continue

        actual_sha = compute_sha256(target_path)
        if actual_sha == expected_sha:
            files_valid_count += 1
            files_detail.append({
                "path": rel_str,
                "exists": True,
                "valid": True,
                "sha256": actual_sha,
            })
        else:
            actions.append(f"Fix checksum mismatch in source file: {rel_str}")
            overall_valid = False
            files_detail.append({
                "path": rel_str,
                "exists": True,
                "valid": False,
                "sha256": actual_sha,
                "expected_sha256": expected_sha,
            })

    # 3. Official CLIP weights verification
    existing_weights_path, canonical_weights_path = locate_clip_weights(root)
    weights_info: Dict[str, Any] = {
        "url": OFFICIAL_CLIP_WEIGHT_URL,
        "target_path": str(canonical_weights_path.relative_to(root)),
        "expected_sha256": OFFICIAL_CLIP_WEIGHT_SHA256,
        "expected_size": OFFICIAL_CLIP_WEIGHT_SIZE,
        "exists": existing_weights_path is not None,
        "valid": False,
    }

    if existing_weights_path is None:
        actions.append(
            f"Download official ViT-B/32 CLIP weights to {canonical_weights_path.relative_to(root)} "
            f"(SHA256: {OFFICIAL_CLIP_WEIGHT_SHA256[:10]}..., size: {OFFICIAL_CLIP_WEIGHT_SIZE} bytes)"
        )
        overall_valid = False
    else:
        actual_size = existing_weights_path.stat().st_size
        actual_sha = compute_sha256(existing_weights_path)
        weights_info["actual_path"] = str(existing_weights_path.relative_to(root))
        weights_info["actual_size"] = actual_size
        weights_info["actual_sha256"] = actual_sha

        size_ok = actual_size == OFFICIAL_CLIP_WEIGHT_SIZE
        sha_ok = actual_sha == OFFICIAL_CLIP_WEIGHT_SHA256

        if size_ok and sha_ok:
            weights_info["valid"] = True
        else:
            overall_valid = False
            if not size_ok:
                actions.append(
                    f"Official CLIP weights size mismatch at {existing_weights_path.relative_to(root)}: "
                    f"expected {OFFICIAL_CLIP_WEIGHT_SIZE}, got {actual_size}"
                )
            if not sha_ok:
                actions.append(
                    f"Official CLIP weights checksum mismatch at {existing_weights_path.relative_to(root)}: "
                    f"expected {OFFICIAL_CLIP_WEIGHT_SHA256}, got {actual_sha}"
                )

    # 4. Isolated imports from ROOT/.runtime-verifier
    ensure_runtime_sys_path(root)
    imports_status: Dict[str, Any] = {}

    for pkg_name, expected_ver in PINNED_PIP_PACKAGES:
        try:
            mod = __import__(pkg_name)
            ver = getattr(mod, "__version__", None)
            mod_file = getattr(mod, "__file__", "")
            ver_ok = (ver == expected_ver) if ver else True
            imports_status[pkg_name] = {
                "available": True,
                "version": ver,
                "expected_version": expected_ver,
                "file": mod_file,
                "valid": ver_ok,
            }
            if not ver_ok:
                actions.append(
                    f"Reinstall pinned package {pkg_name}=={expected_ver} in .runtime-verifier (found {ver})"
                )
                overall_valid = False
        except Exception as exc:
            actions.append(
                f"Install pinned dependency {pkg_name}=={expected_ver} into .runtime-verifier"
            )
            overall_valid = False
            imports_status[pkg_name] = {
                "available": False,
                "error": str(exc),
                "expected_version": expected_ver,
                "valid": False,
            }

    # Verify clip module import
    try:
        import clip
        clip_file = getattr(clip, "__file__", "")
        clip_ok = hasattr(clip, "load") and hasattr(clip, "available_models")
        imports_status["clip"] = {
            "available": True,
            "file": clip_file,
            "valid": clip_ok,
        }
        if not clip_ok:
            actions.append("Verify clip/__init__.py and clip/clip.py export load and available_models")
            overall_valid = False
    except Exception as exc:
        actions.append("Install and verify CLIP runtime module in .runtime-verifier/clip")
        overall_valid = False
        imports_status["clip"] = {
            "available": False,
            "error": str(exc),
            "valid": False,
        }

    # 5. Torch and PIL availability from environment
    env_status: Dict[str, Any] = {}
    try:
        import torch
        env_status["torch"] = {
            "available": True,
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "valid": True,
        }
    except Exception as exc:
        actions.append("Install PyTorch into current Python environment (.venv)")
        overall_valid = False
        env_status["torch"] = {
            "available": False,
            "error": str(exc),
            "valid": False,
        }

    try:
        import PIL
        from PIL import Image  # noqa: F401
        env_status["PIL"] = {
            "available": True,
            "version": getattr(PIL, "__version__", "unknown"),
            "valid": True,
        }
    except Exception as exc:
        actions.append("Install Pillow into current Python environment (.venv)")
        overall_valid = False
        env_status["PIL"] = {
            "available": False,
            "error": str(exc),
            "valid": False,
        }

    return {
        "valid": overall_valid,
        "actions": actions,
        "source_json": source_json_status,
        "source_files": {
            "total": len(recorded_files),
            "valid_count": files_valid_count,
            "items": files_detail,
        },
        "weights": weights_info,
        "runtime_imports": imports_status,
        "environment": env_status,
    }


def download_bounded_verified(
    url: str,
    target_path: Path,
    expected_sha: str,
    expected_size: Optional[int] = None,
    timeout: int = 30,
    chunk_size: int = 64 * 1024,
    root: Path = ROOT,
) -> None:
    """Download file over HTTP(S) in chunks with timeout, verifying SHA before atomic replacement."""
    if not is_path_safe_target(target_path, root):
        raise ValueError(f"Unsafe destination path outside allowed targets: {target_path}")

    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Skip if already valid
    if target_path.is_file():
        current_sha = compute_sha256(target_path)
        if current_sha == expected_sha.lower():
            if expected_size is None or target_path.stat().st_size == expected_size:
                return

    # Create temporary file inside same parent directory for atomic replace
    temp_fd, temp_path_str = tempfile.mkstemp(
        prefix=f".tmp_{target_path.name}_",
        dir=str(target_path.parent),
    )
    os.close(temp_fd)
    temp_path = Path(temp_path_str)

    try:
        hasher = hashlib.sha256()
        bytes_received = 0
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "SHWD-Helmet-Verifier-Setup/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            with temp_path.open("wb") as out_f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
                    bytes_received += len(chunk)

        digest = hasher.hexdigest().lower()
        if digest != expected_sha.lower():
            raise ValueError(
                f"Checksum mismatch downloading {url}: expected {expected_sha}, got {digest}"
            )
        if expected_size is not None and bytes_received != expected_size:
            raise ValueError(
                f"Size mismatch downloading {url}: expected {expected_size}, got {bytes_received}"
            )

        replace_with_retry(temp_path, target_path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def ensure_canonical_source_json(root: Path = ROOT) -> None:
    """Preserve existing valid source.json; fail explicitly if invalid; write canonical only if missing."""
    target = root / SOURCE_JSON_REL
    if target.is_file():
        load_source_config(root)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    canonical_text = json.dumps(BUNDLED_SOURCE_CONFIG, indent=2) + "\n"
    target.write_text(canonical_text, encoding="utf-8")


def run_install(root: Path = ROOT) -> None:
    """Explicitly download pinned official CLIP source files, official weights, and isolated pip packages."""
    runtime_dir = root / RUNTIME_DIR_REL
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # 1. Provenance manifest: fail explicitly if invalid, write canonical only if missing
    ensure_canonical_source_json(root)
    cfg, _ = load_source_config(root)

    # 2. Official pinned source files (never trust arbitrary download URLs from local manifest)
    for item in BUNDLED_SOURCE_CONFIG["files"]:
        rel_str = item["path"].replace("\\", "/")
        target_path = root / Path(rel_str)
        download_bounded_verified(
            url=item["source"],
            target_path=target_path,
            expected_sha=item["sha256"],
            root=root,
        )

    # 3. Official ViT-B/32 weights (download into weights/clip, never trust arbitrary local URLs)
    weights_target = root / PRIMARY_WEIGHT_RELPATH
    download_bounded_verified(
        url=OFFICIAL_CLIP_WEIGHT_URL,
        target_path=weights_target,
        expected_sha=OFFICIAL_CLIP_WEIGHT_SHA256,
        expected_size=OFFICIAL_CLIP_WEIGHT_SIZE,
        root=root,
    )

    # 4. Isolated pip packages with --target and --no-deps
    pkgs = [f"{name}=={ver}" for name, ver in PINNED_PIP_PACKAGES]
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--target",
        str(runtime_dir),
        "--no-deps",
        *pkgs,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local optional semantic verifier dependencies setup and status checker."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--check",
        action="store_true",
        help="Check offline status of pinned files, weights, isolated imports, and torch/PIL.",
    )
    group.add_argument(
        "--install",
        action="store_true",
        help="Explicitly download official CLIP files, weights, and install isolated dependencies.",
    )
    args = parser.parse_args()

    if args.install:
        try:
            run_install(ROOT)
        except Exception as exc:
            print(f"Install failed: {exc}", file=sys.stderr)
            sys.exit(1)
        report = run_check(ROOT)
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["valid"] else 1)

    if args.check:
        report = run_check(ROOT)
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
