"""Create immutable experiment inputs, launch frozen code, and compare runs (stdlib only)."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/runs"
DATASETS = ROOT / "experiments/datasets"
TRAIN_KEYS = {
    "model",
    "revision",
    "max_length",
    "batch_size",
    "eval_batch_size",
    "gradient_accumulation",
    "epochs",
    "learning_rate",
    "lora_rank",
    "precision",
    "gradient_checkpointing",
    "workers",
    "seed",
}
OPTIONAL_TRAIN_KEYS = {
    "low_loss_weight",
    "middle_loss_weight",
    "high_loss_weight",
    "mse_coefficient",
    "selection_metric",
    "early_stopping_patience",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", value):
        raise ValueError(
            "Names must contain only ASCII letters, numbers, _ and - (max 120 chars)"
        )
    return value


def project_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def run_path(value):
    p = RUNS / name(value)
    if not (p / "run.json").is_file():
        raise FileNotFoundError(f"Unknown run: {value}")
    return p


def dataset_record(dataset_id, split_dir):
    manifest_path = split_dir / "manifest.json"
    manifest = read(manifest_path)
    splits = {}
    for split in ("train", "validation", "test"):
        p = (split_dir / f"{split}.jsonl").resolve()
        sha = digest(p)
        if sha != manifest["splits"][split]["sha256"]:
            raise ValueError(f"{split} does not match the preparation manifest")
        splits[split] = {
            "path": str(p),
            "sha256": sha,
            "rows": manifest["splits"][split]["rows"],
        }
    return {
        "id": dataset_id,
        "registered_at": now(),
        "source_sha256": manifest["source_sha256"],
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": digest(manifest_path),
        "splits": splits,
    }


def register_dataset(args):
    p = DATASETS / (name(args.id) + ".json")
    if p.exists():
        raise FileExistsError(f"Dataset version already registered: {p}")
    write(p, dataset_record(args.id, project_path(args.split_dir)))
    print(p)


def git_info():
    def git(*args):
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "commit": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "note": "Source snapshot is authoritative when the worktree has uncommitted files.",
    }


def snapshot(folder):
    targets = []
    for directory in ("src", "tools"):
        for p in sorted((ROOT / directory).glob("*.py")):
            targets.append(p)
    targets += [ROOT / p for p in ("pyproject.toml", "uv.lock", ".python-version")]
    hashes = {}
    for p in targets:
        relative = p.relative_to(ROOT)
        target = folder / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        hashes[str(Path("source") / relative)] = digest(target)
    write(folder / "source_manifest.json", hashes)
    packages = sorted(
        (d.metadata["Name"], d.version)
        for d in importlib.metadata.distributions()
        if d.metadata["Name"]
    )
    hardware = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if shutil.which("nvidia-smi")
        else None
    )
    write(
        folder / "environment.json",
        {
            "gpu_inventory": hardware.stdout.strip()
            if hardware and hardware.returncode == 0
            else None,
            "python": sys.version,
            "executable": sys.executable,
            "platform": sys.platform,
            "packages": dict(packages),
            "git": git_info(),
        },
    )


def validate_config(config):
    expected = {
        "schema_version",
        "experiment",
        "description",
        "dataset",
        "gpus",
        "nproc_per_node",
        "training",
    }
    if set(config) != expected or config["schema_version"] != 1:
        raise ValueError(f"Config schema requires exactly: {sorted(expected)}")
    name(config["experiment"])
    name(config["dataset"])
    if not TRAIN_KEYS <= set(config["training"]) or set(config["training"]) - (
        TRAIN_KEYS | OPTIONAL_TRAIN_KEYS
    ):
        raise ValueError(
            f"Required training settings: {sorted(TRAIN_KEYS)}; optional: {sorted(OPTIONAL_TRAIN_KEYS)}"
        )
    devices = config["gpus"].split(",")
    if (
        not devices
        or any(not d.isdigit() for d in devices)
        or len(set(devices)) != len(devices)
        or type(config["nproc_per_node"]) is not int
        or config["nproc_per_node"] != len(devices)
    ):
        raise ValueError("gpus must be unique numeric IDs and match nproc_per_node")
    train = config["training"]
    for key in (
        "max_length",
        "batch_size",
        "eval_batch_size",
        "gradient_accumulation",
        "lora_rank",
    ):
        if type(train[key]) is not int or train[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(train["workers"]) is not int or train["workers"] < 0:
        raise ValueError("workers must be a nonnegative integer")
    if (
        type(train["seed"]) is not int
        or type(train["gradient_checkpointing"]) is not bool
    ):
        raise ValueError(
            "seed must be an integer; gradient_checkpointing must be boolean"
        )
    for key in ("epochs", "learning_rate"):
        if type(train[key]) not in (int, float) or not 0 < train[key] < float("inf"):
            raise ValueError(f"{key} must be finite and positive")
    for key in ("low_loss_weight", "middle_loss_weight", "high_loss_weight"):
        value = train.get(key, 1.0)
        if type(value) not in (float, int) or not 0 < value < float("inf"):
            raise ValueError(f"{key} must be finite and positive")
    mse = train.get("mse_coefficient", 0.0)
    if type(mse) not in (float, int) or not 0 <= mse < float("inf"):
        raise ValueError("mse_coefficient must be finite and nonnegative")
    if train.get("selection_metric", "soft_bce") not in (
        "soft_bce",
        "mae",
        "middle_mae",
        "macro_mae",
    ):
        raise ValueError("Invalid selection_metric")
    patience = train.get("early_stopping_patience", 2)
    if type(patience) is not int or patience < 1:
        raise ValueError("early_stopping_patience must be a positive integer")
    if train["precision"] not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError("Invalid precision")
    if train["model"] != "Qwen/Qwen3-0.6B-Base" or not isinstance(
        train["revision"], str
    ):
        raise ValueError("This trainer supports Qwen/Qwen3-0.6B-Base only")


def create_run(args):
    config = read(project_path(args.config))
    validate_config(config)
    dataset = read(DATASETS / (config["dataset"] + ".json"))
    check_dataset(dataset)
    run_id = name(
        args.name
        or f"{config['experiment']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    folder = RUNS / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "config.json", config)
    write(folder / "dataset.json", dataset)
    shutil.copy2(dataset["manifest_path"], folder / "dataset_manifest.json")
    snapshot(folder)
    setting_doc = project_path(args.config).with_suffix(".md")
    if setting_doc.is_file():
        shutil.copy2(setting_doc, folder / "EXPERIMENT.md")
    else:
        (folder / "EXPERIMENT.md").write_text(
            f"# {run_id}: 실험 설정\n\n{config['description']}\n\n"
            f"데이터: `{config['dataset']}`; 학습 준비만 완료.\n\n"
            "```json\n" + json.dumps(config, ensure_ascii=False, indent=2) + "\n```\n\n"
            f"실행: `uv run --locked python tools/experiments.py train --run {run_id}`\n",
            encoding="utf-8",
        )
    integrity = read(folder / "source_manifest.json")
    for filename in (
        "config.json",
        "dataset.json",
        "dataset_manifest.json",
        "environment.json",
    ):
        integrity[filename] = digest(folder / filename)
    if (folder / "EXPERIMENT.md").exists():
        integrity["EXPERIMENT.md"] = digest(folder / "EXPERIMENT.md")
    write(folder / "input_manifest.json", integrity)
    write(
        folder / "run.json",
        {
            "run_id": run_id,
            "experiment": config["experiment"],
            "dataset": config["dataset"],
            "created_at": now(),
            "status": "prepared",
            "provenance": "captured_before_training",
            "input_manifest_sha256": digest(folder / "input_manifest.json"),
            "evaluations": [],
        },
    )
    for part in ("logs", "analysis", "presentations", "evaluation"):
        (folder / part).mkdir()
    print(
        f"Prepared: {run_id}\nTrain: uv run python tools/experiments.py train --run {run_id}"
    )


def check_dataset(dataset):
    for split, record in dataset["splits"].items():
        if digest(record["path"]) != record["sha256"]:
            raise ValueError(f"Dataset {split} changed; register a new dataset version")
    if digest(dataset["manifest_path"]) != dataset["manifest_sha256"]:
        raise ValueError("Dataset manifest changed")


def check_inputs(folder):
    meta = read(folder / "run.json")
    if meta["provenance"] != "captured_before_training":
        raise ValueError(
            "Imported historical run cannot be retrained; create a new run"
        )
    if digest(folder / "input_manifest.json") != meta["input_manifest_sha256"]:
        raise ValueError("Input manifest changed")
    for filename, sha in read(folder / "input_manifest.json").items():
        if digest(folder / filename) != sha:
            raise ValueError(f"Frozen input changed: {filename}; create a new run")
    for filename in ("pyproject.toml", "uv.lock", ".python-version"):
        if digest(ROOT / filename) != digest(folder / "source" / filename):
            raise ValueError(
                "Project environment changed; restore the captured lock/config or create a new run"
            )
    check_dataset(read(folder / "dataset.json"))


@contextmanager
def exclusive(folder):
    lock = folder / ".active.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise RuntimeError(
            f"Run is locked: {lock}. If a process was killed, check it has stopped before removing this file."
        )
    with os.fdopen(fd, "w") as f:
        f.write(f"pid={os.getpid()}\nstarted={now()}\n")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def launch(folder, command, log_path, environment):
    env = os.environ.copy()
    env.update(environment)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        log.write(
            json.dumps(
                {
                    "command": command,
                    "cwd": str(ROOT),
                    "env_overrides": environment,
                    "started_at": now(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return process.wait()
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise


def train(args):
    folder = run_path(args.run)
    with exclusive(folder):
        check_inputs(folder)
        meta = read(folder / "run.json")
        config = read(folder / "config.json")
        model = folder / "model"
        if meta["status"] in ("completed", "superseded"):
            raise ValueError(
                "Completed or superseded runs cannot be trained; create a new run"
            )
        if args.resume:
            checkpoint = model / name(args.resume)
            if (
                not re.fullmatch(r"checkpoint-\d+", args.resume)
                or not (checkpoint / "trainer_state.json").is_file()
            ):
                raise ValueError("Resume requires an existing checkpoint-N in this run")
        elif model.exists() and any(model.iterdir()):
            raise ValueError(
                "Partial output exists; explicitly resume a checkpoint or create a new run"
            )
        dataset = read(folder / "dataset.json")
        command = [
            "uv",
            "run",
            "--locked",
            "--project",
            str(ROOT),
            "torchrun",
            "--standalone",
            f"--nproc_per_node={config['nproc_per_node']}",
            str(folder / "source/src/train_classifier.py"),
            "--train-file",
            dataset["splits"]["train"]["path"],
            "--validation-file",
            dataset["splits"]["validation"]["path"],
            "--output-dir",
            str(model),
        ]
        for key, value in config["training"].items():
            flag = "--" + key.replace("_", "-")
            if key == "gradient_checkpointing":
                if value:
                    command.append(flag)
            else:
                command += [flag, str(value)]
        if args.resume:
            command += ["--resume-from-checkpoint", str(checkpoint)]
        tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        meta.update(
            status="training", training_started_at=now(), training_command=command
        )
        write(folder / "run.json", meta)
        try:
            code = launch(
                folder,
                command,
                folder / f"logs/train_{tag}.log",
                {
                    "CUDA_VISIBLE_DEVICES": config["gpus"],
                    "TOKENIZERS_PARALLELISM": "false",
                },
            )
            if code == 0 and not (model / "final/run_config.json").is_file():
                raise RuntimeError("Training exited without final/run_config.json")
            if code == 0:
                model_metadata = read(model / "final/run_config.json")
                write(folder / "model_metadata.json", model_metadata)
                write(
                    folder / "training_metrics.json",
                    {
                        "train": model_metadata["train_metrics"],
                        "validation": model_metadata["validation_metrics"],
                    },
                )
            meta.update(
                status="completed" if code == 0 else "failed", training_exit_code=code
            )
        except BaseException:
            meta["status"] = "interrupted"
            raise
        finally:
            meta["training_finished_at"] = now()
            write(folder / "run.json", meta)
        if code:
            raise SystemExit(code)


def evaluate(args):
    folder = run_path(args.run)
    with exclusive(folder):
        meta = read(folder / "run.json")
        if meta["status"] != "completed":
            raise ValueError("Only completed runs can be evaluated")
        if meta["provenance"] == "captured_before_training":
            check_inputs(folder)
        else:
            check_dataset(read(folder / "dataset.json"))
        name(args.gpu)
        if not args.gpu.isdigit() or args.batch_size < 1:
            raise ValueError("gpu must be one numeric ID; batch-size must be positive")
        evaluation_id = name(
            args.name or "test_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        output = folder / "evaluation" / evaluation_id
        output.mkdir(exist_ok=False)
        record = {
            "id": evaluation_id,
            "split": "test",
            "started_at": now(),
            "status": "running",
        }
        write(output / "evaluation.json", record)
        dataset = read(folder / "dataset.json")
        command = [
            "uv",
            "run",
            "--locked",
            "--project",
            str(ROOT),
            "python",
            str(folder / "source/src/evaluate.py"),
            "--model-dir",
            str(folder / "model/final"),
            "--test-file",
            dataset["splits"]["test"]["path"],
            "--output-dir",
            str(output),
            "--batch-size",
            str(args.batch_size),
            "--save-predictions",
        ]
        record["command"] = command
        try:
            code = launch(
                folder,
                command,
                folder / f"logs/eval_{evaluation_id}.log",
                {"CUDA_VISIBLE_DEVICES": args.gpu, "TOKENIZERS_PARALLELISM": "false"},
            )
            record.update(status="completed" if code == 0 else "failed", exit_code=code)
        except BaseException:
            record["status"] = "interrupted"
            raise
        finally:
            record["finished_at"] = now()
            write(output / "evaluation.json", record)
            meta.setdefault("evaluations", []).append(record)
            write(folder / "run.json", meta)
        if code:
            raise SystemExit(code)
        print(f"Evaluation saved: {output}")


def compare(args):
    entries = []
    for folder in sorted(RUNS.glob("*")):
        if not (folder / "run.json").exists():
            continue
        meta = read(folder / "run.json")
        config = read(folder / "config.json")
        train_config = folder / "model_metadata.json"
        if not train_config.exists():
            train_config = folder / "model/final/run_config.json"
        validation = (
            read(train_config).get("validation_metrics", {})
            if train_config.exists()
            else {}
        )

        def add(evaluation_id="", metrics=None, test_hash=""):
            m = metrics or {}
            entries.append(
                {
                    "run": folder.name,
                    "status": meta["status"],
                    "dataset": meta["dataset"],
                    "epochs": config["training"]["epochs"],
                    "seed": config["training"]["seed"],
                    "val_mae": validation.get("eval_mae"),
                    "val_middle_mae": validation.get("eval_middle_mae"),
                    "val_macro_mae": validation.get(
                        "eval_macro_mae",
                        (
                            sum(
                                validation[k]
                                for k in (
                                    "eval_low_mae",
                                    "eval_middle_mae",
                                    "eval_high_mae",
                                )
                            )
                            / 3
                            if all(
                                k in validation
                                for k in (
                                    "eval_low_mae",
                                    "eval_middle_mae",
                                    "eval_high_mae",
                                )
                            )
                            else None
                        ),
                    ),
                    "evaluation": evaluation_id,
                    "test_sha256": test_hash,
                    "test_mae": m.get("test_mae"),
                    "test_middle_mae": m.get("test_middle_mae"),
                    "test_high_mae": m.get("test_high_mae"),
                    "test_soft_bce": m.get("test_soft_bce"),
                }
            )

        evaluations = [
            e for e in meta.get("evaluations", []) if e["status"] == "completed"
        ]
        if evaluations:
            for e in evaluations:
                result = read(folder / "evaluation" / e["id"] / "metrics.json")
                add(e["id"], result["metrics"], result["test_sha256"])
        else:
            add()
    headings = [
        "run",
        "status",
        "dataset",
        "epochs",
        "seed",
        "val_mae",
        "val_middle_mae",
        "val_macro_mae",
        "evaluation",
        "test_mae",
        "test_middle_mae",
        "test_high_mae",
    ]

    def fmt(value):
        return (
            f"{value:.6f}"
            if isinstance(value, float)
            else str(value)
            if value is not None
            else "—"
        )

    markdown = "# 실험 비교"
    markdown += (
        "\n\n"
        + "| "
        + " | ".join(headings)
        + " |\n| "
        + " | ".join(["---"] * len(headings))
        + " |\n"
    )
    markdown += "\n".join(
        "| " + " | ".join(fmt(row[k]) for k in headings) + " |" for row in entries
    )
    markdown += (
        "\n\n낮을수록 좋은 오차 지표입니다. 전체 MAE와 중간 구간 MAE를 함께 봅니다.\n"
    )
    hashes = {row["test_sha256"] for row in entries if row["test_sha256"]}
    if len(hashes) > 1:
        markdown += "\n**주의: 서로 다른 test 파일 결과가 포함되어 직접 순위 비교할 수 없습니다.**\n"
    else:
        markdown += "\n실험 선택은 validation을 사용하고 test 반복 관찰에 따른 선택 편향을 주의합니다.\n"
    write(ROOT / "experiments/comparison.json", entries)
    (ROOT / "experiments/COMPARISON.md").write_text(markdown, encoding="utf-8")
    print(markdown)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("register-data")
    q.add_argument("--id", required=True)
    q.add_argument("--split-dir", required=True)
    q.set_defaults(func=register_dataset)
    q = sub.add_parser("new")
    q.add_argument("--config", required=True)
    q.add_argument("--name")
    q.set_defaults(func=create_run)
    q = sub.add_parser("train")
    q.add_argument("--run", required=True)
    q.add_argument("--resume", help="checkpoint-N within the same run")
    q.set_defaults(func=train)
    q = sub.add_parser("evaluate")
    q.add_argument("--run", required=True)
    q.add_argument("--name")
    q.add_argument("--gpu", default="0")
    q.add_argument("--batch-size", type=int, default=64)
    q.set_defaults(func=evaluate)
    q = sub.add_parser("compare")
    q.set_defaults(func=compare)
    args = p.parse_args()
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as e:
        p.exit(1, f"Error: {e}\n")


if __name__ == "__main__":
    main()
