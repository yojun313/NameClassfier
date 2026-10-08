"""One-time archival of the completed baseline, preserving old paths as symlinks."""

import shutil
from pathlib import Path
from experiments import ROOT, RUNS, dataset_record, digest, now, read, snapshot, write

RUN_ID = "v001_baseline_20261008"
folder = RUNS / RUN_ID


def relocate(old, new):
    if old.is_symlink() and old.resolve() == new.resolve():
        return
    if new.exists():
        raise FileExistsError(f"Refusing to replace {new}")
    new.parent.mkdir(parents=True, exist_ok=True)
    old.rename(new)
    old.symlink_to(
        Path(__import__("os").path.relpath(new, old.parent)),
        target_is_directory=new.is_dir(),
    )


def main():
    if folder.exists():
        raise FileExistsError("Baseline already imported; do not repeat migration")
    folder.mkdir(parents=True)
    relocate(ROOT / "pcss.llm_names.json", ROOT / "data/raw/names-v001.json")
    relocate(ROOT / "data/pattern_splits_full", ROOT / "data/versions/names-v001")
    dataset = dataset_record("names-v001", ROOT / "data/versions/names-v001")
    write(ROOT / "experiments/datasets/names-v001.json", dataset)
    write(folder / "dataset.json", dataset)
    shutil.copy2(dataset["manifest_path"], folder / "dataset_manifest.json")
    relocate(ROOT / "artifacts/qwen3-pattern-full", folder / "model")
    relocate(ROOT / "reports/pattern-full-test", folder / "evaluation/test-001")
    for part in ("analysis", "presentations", "logs"):
        (folder / part).mkdir()
    for filename in ("FINETUNING_RESULTS.md", "RESULTS_ANALYSIS.json", "figures"):
        relocate(ROOT / "reports" / filename, folder / "analysis" / filename)
    (folder / "analysis/pattern-full-test").symlink_to(
        "../evaluation/test-001", target_is_directory=True
    )
    # Keep local links in the archived report usable after relocation.
    report = folder / "analysis/FINETUNING_RESULTS.md"
    report.write_text(
        report.read_text()
        .replace("../artifacts/qwen3-pattern-full/", "../model/")
        .replace(
            "../artifacts/qwen3-pattern-full/trainer_state.json",
            "../model/trainer_state.json",
        ),
        encoding="utf-8",
    )
    for old in sorted((ROOT / "presentations").iterdir()):
        if old.is_file() and not old.is_symlink():
            relocate(old, folder / "presentations" / old.name)
    baseline_config = read(ROOT / "configs/experiments/v001_baseline.json")
    # Original execution requested main/auto; resolved revision and BF16 are in model/final/run_config.json.
    baseline_config["training"]["revision"] = "main"
    baseline_config["training"]["precision"] = "auto"
    write(folder / "config.json", baseline_config)
    snapshot(folder)
    final = read(folder / "model/final/run_config.json")
    write(folder / "model_metadata.json", final)
    write(
        folder / "training_metrics.json",
        {"train": final["train_metrics"], "validation": final["validation_metrics"]},
    )
    record = {
        "id": "test-001",
        "split": "test",
        "status": "completed",
        "provenance": "imported_existing_evaluation",
        "imported_at": now(),
    }
    write(folder / "evaluation/test-001/evaluation.json", record)
    write(
        folder / "run.json",
        {
            "run_id": RUN_ID,
            "experiment": "v001_baseline",
            "dataset": "names-v001",
            "status": "completed",
            "created_at": None,
            "imported_at": now(),
            "provenance": "imported_historical_run",
            "source_snapshot_note": "Captured at import after analysis changes, not proven identical to original training code. Original run_config and trainer_state are preserved.",
            "training_metrics": final["train_metrics"],
            "evaluations": [record],
        },
    )
    (folder / "README.md").write_text(
        "# v001 완료 실험\n\n"
        "기존 전체 학습 결과를 이동해 등록했다. 원본 모델·trainer_state·run_config는 수정하지 않았다. "
        "source/는 등록 시점의 코드 사본이며 실제 학습 당시 코드와 정확히 일치한다고 보장하지 않는다. "
        "기존 경로는 심볼릭 링크로 유지한다.\n\n"
        "- 모델: model/final\n- test: evaluation/test-001\n- 보고서: analysis/FINETUNING_RESULTS.md\n"
        "- 발표: presentations/NameClassifier_Finetuning_Overview.pptx\n",
        encoding="utf-8",
    )
    print(f"Imported {folder}")


if __name__ == "__main__":
    main()
