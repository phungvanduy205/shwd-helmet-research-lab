"""Sequential GPU experiments with restartable evaluation and automatic publication."""
import argparse
import atexit
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def acquire_gpu_workflow():
    path = ROOT / "runs/workflow.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    if not path.stat().st_size:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SystemExit("Another experiment workflow is active. Do not run two GPU workflows.")
    atexit.register(handle.close)
    return handle


def replace_with_retry(source, target):
    # Windows readers and antivirus can briefly deny replacing an open file.
    for attempt in range(40):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.1)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    replace_with_retry(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="shwd_full_20261019")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--adopt-first", action="store_true", help="Wait for the already running YOLOv8 experiment")
    args = parser.parse_args()
    if Path(args.prefix).name != args.prefix or args.epochs < 1 or args.batch < 1:
        parser.error("Invalid experiment prefix / training parameters")
    lease = acquire_gpu_workflow()
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
           "YOLO_CONFIG_DIR": str(ROOT / "backend/ultralytics-settings")}
    state = {"prefix": args.prefix, "state": "running", "stage": "starting", "runs": [],
             "startedAt": datetime.now(timezone.utc).isoformat()}
    state_file = ROOT / "runs" / "workflow.json"

    def status(stage, **updates):
        state.update(stage=stage, updatedAt=datetime.now(timezone.utc).isoformat(), **updates)
        atomic_json(state_file, state)

    def execute(script, *arguments):
        command = [sys.executable, "-X", "utf8", str(ROOT / "scripts" / script), *map(str, arguments)]
        print("Running:", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    try:
        status("audit")
        if os.name == "nt":
            subprocess.Popen([sys.executable, str(ROOT / "scripts/keep_awake.py")], cwd=ROOT, env=env,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        execute("audit_dataset.py")
        for index, key in enumerate(("yolov8", "yolo11")):
            name = f"{key}n_{args.prefix}"
            run = ROOT / "runs" / name
            state["runs"].append(name)
            status(f"training:{key}")
            manifest = run / "shwd-run.json"
            if index == 0 and args.adopt_first and not manifest.is_file():
                while not manifest.is_file():
                    progress_path = run / "status.json"
                    if progress_path.exists():
                        progress = json.loads(progress_path.read_text(encoding="utf-8"))
                        if progress.get("state") == "failed":
                            raise RuntimeError(f"First training failed: {progress.get('error')}")
                    time.sleep(10)
                    status(f"training:{key}")
            elif not manifest.is_file():
                resume = ["--resume"] if (run / "weights/last.pt").is_file() else []
                execute("train.py", "--model", key, "--name", name, "--epochs", args.epochs,
                        "--batch", args.batch, "--workers", args.workers, "--device", args.device, *resume)
            config = json.loads(manifest.read_text(encoding="utf-8"))
            if config["epochs"] != args.epochs or config["batch"] != args.batch or config["model"] != key:
                raise ValueError("Existing run configuration differs. Use its original settings or a new prefix.")
            for split in ("val", "train", "test"):
                status(f"evaluation:{key}:{split}")
                if not (run / f"metrics-{split}.json").is_file():
                    execute("evaluate.py", "--run", run, "--split", split, "--device", args.device)
            status(f"analysis:{key}")
            if not (run / "error-analysis/summary.json").is_file():
                execute("analyze_errors.py", "--run", run, "--device", args.device)
            status(f"registration:{key}")
            execute("register_model.py", "--run", run)
            execute("publish_results.py", "--runs", *[ROOT / "runs" / item for item in state["runs"]])
        status("report")
        execute("generate_report.py", "--runs", *[ROOT / "runs" / item for item in state["runs"]])
        status("verification")
        execute("verify_completion.py", "--runs", *[ROOT / "runs" / item for item in state["runs"]])
        status("completed", state="completed")
    except BaseException as exc:
        status(state["stage"], state="failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
