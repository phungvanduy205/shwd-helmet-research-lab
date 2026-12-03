"""Match frozen inventory digests identically on Windows and POSIX."""
import hashlib
from pathlib import Path


def inventory_digest(directory: Path, suffixes: tuple[str, ...], expected_count: int):
    # WindowsPath ordering case-folds names; the frozen audit sorts name strings.
    files = sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in suffixes),
                   key=lambda path: path.name)
    if len(files) != expected_count:
        raise ValueError(f"Frozen inventory count mismatch: {directory}")
    digest = hashlib.sha256()
    for path in files:
        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update((path.name+":"+file_digest+"\n").encode("utf-8"))
    return digest.hexdigest()
