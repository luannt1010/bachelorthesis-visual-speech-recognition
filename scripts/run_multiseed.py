import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("b0_gru", "b0_lstm", "p0", "p1", "b1")
DEFAULT_MODELS = ("b0_gru", "b0_lstm", "b1")
DEFAULT_CONFIGS = {
    "b0_gru": "configs/b0_gru.yaml",
    "b0_lstm": "configs/b0_lstm.yaml",
    "p0": "configs/p0_conformer.yaml",
    "p1": "configs/p1_vit_conformer.yaml",
    "b1": "configs/b1_finetune.yaml",
}


def _check_model_config(model, cfg, config_path):
    """Không để config của P0 chạy dưới tên B0 hoặc ngược lại."""
    model_cfg = cfg.get("model") or {}
    frontend = str((model_cfg.get("frontend") or {}).get("type", "conv3d_2d")).lower()
    encoder = str((model_cfg.get("encoder") or {}).get("type", "bigru")).lower()
    cell = str((model_cfg.get("decoder") or {}).get("cell_type", "gru")).lower()
    if model in ("b0_gru", "b0_lstm"):
        ok = frontend != "video_vit" and encoder == "bigru" and cell == model.split("_")[-1]
    elif model == "p0":
        ok = frontend != "video_vit" and encoder == "conformer"
    else:
        ok = frontend == "video_vit"
    if not ok:
        raise ValueError(
            f"{config_path}: frontend={frontend}, encoder={encoder}, decoder={cell} does not match {model}"
        )


def _repo_path(path):
    return (ROOT / path).resolve()


def build_jobs(model_configs, seeds, runs_dir, manifests, b0_python, b1_python):
    jobs = []
    used_dirs = set()
    for model, config_path in model_configs.items():
        with _repo_path(config_path).open(encoding="utf-8") as file:
            cfg = yaml.safe_load(file)

        if model == "b1":
            exp_name = "b1_finetune"
            cfg.update(manifests)
            inputs = [cfg["encoder_checkpoint"]]
        else:
            exp_name = cfg["experiment"]["name"]
            if not exp_name or Path(exp_name).name != exp_name or exp_name.startswith("."):
                raise ValueError(f"Invalid experiment name: {exp_name!r}")
            _check_model_config(model, cfg, config_path)
            cfg["data"].update(manifests)
            cfg["experiment"]["trained_data"] = Path(manifests["train_manifest"]).stem
            cfg["experiment"]["runs_dir"] = str(runs_dir)
            inputs = [cfg["data"]["vocab_path"]]

        for seed in seeds:
            run_dir = runs_dir / f"{exp_name}_seed{seed}"
            if run_dir in used_dirs:
                raise ValueError(f"More than one job writes to {run_dir}")
            used_dirs.add(run_dir)
            config_out = runs_dir / ".configs" / f"{run_dir.name}.yaml"

            if model == "b1":
                job_cfg = dict(cfg, seed=seed, run_dir=str(run_dir))
                command = [str(b1_python), "-m", "scripts.finetune_b1", "--config", str(config_out),
                           "--out_dir", str(run_dir)]
            else:
                job_cfg = dict(cfg, experiment=dict(cfg["experiment"], seed=seed))
                command = [str(b0_python), "-m", "scripts.train_b0", "--config", str(config_out),
                           "--seed", str(seed), "--runs-dir", str(runs_dir)]

            jobs.append({
                "model": model,
                "seed": seed,
                "run_dir": run_dir,
                "config_path": config_out,
                "config": job_cfg,
                "command": command,
                "inputs": [_repo_path(path) for path in (*manifests.values(), *inputs)],
            })
    return jobs


def run_job(job, dry_run=False):
    run_dir = job["run_dir"]
    print(f"[{job['model']} seed={job['seed']}] {run_dir}", flush=True)
    print(subprocess.list2cmdline(job["command"]), flush=True)
    if dry_run:
        return

    config_path = job["config_path"]
    config_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = config_path.with_suffix(".lock")
    with lock_path.open("x"):
        pass
    try:
        if run_dir.exists():
            raise FileExistsError(f"Run already exists: {run_dir}")
        with config_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(job["config"], file, sort_keys=False)
        subprocess.run(job["command"], cwd=ROOT, check=True)
        for name in ("config.yaml", "resource.json", "predictions_val.jsonl", "predictions_test.jsonl"):
            if not (run_dir / name).is_file():
                raise FileNotFoundError(f"Run did not produce {run_dir / name}")
    finally:
        lock_path.unlink()


def evaluate_job(job, split, command_template, dry_run=False):
    run_dir = job["run_dir"]
    predictions = run_dir / f"predictions_{split}.jsonl"
    out_dir = run_dir / "eval" / split
    report_path = out_dir / "eval_report.json"
    command = [arg.replace("{predictions}", str(predictions)).replace("{out_dir}", str(out_dir))
               for arg in command_template]
    if dry_run:
        print(subprocess.list2cmdline(command), flush=True)
        return
    if not predictions.is_file():
        raise FileNotFoundError(f"Missing predictions for evaluation: {predictions}")
    if report_path.is_file():
        print(f"Using existing report: {report_path}", flush=True)
        return
    if out_dir.exists():
        raise FileExistsError(f"Evaluation directory already exists without a report: {out_dir}")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{split}-", dir=out_dir.parent) as folder:
        staged_dir = Path(folder) / split
        staged_dir.mkdir()
        command = [arg.replace("{predictions}", str(predictions)).replace("{out_dir}", str(staged_dir))
                   for arg in command_template]
        print(subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if not (staged_dir / report_path.name).is_file():
            raise FileNotFoundError(f"Evaluator did not produce {report_path.name} for {predictions}")
        staged_dir.rename(out_dir)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--runs-dir", type=Path)
    for model in MODELS:
        parser.add_argument(f"--{model.replace('_', '-')}-config", type=Path, default=Path(DEFAULT_CONFIGS[model]))
    parser.add_argument("--train-manifest", default="data/manifests/train_5h.tsv")
    parser.add_argument("--val-manifest", default="data/manifests/val.tsv")
    parser.add_argument("--test-manifest", default="data/manifests/test.tsv")
    parser.add_argument("--b0-python", default=sys.executable)
    parser.add_argument("--b1-python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--eval-splits", choices=("val", "test"), nargs="+", default=["val"])
    parser.add_argument("--eval-command", nargs=argparse.REMAINDER,
                        help="Evaluator argv. Put this option last and include {predictions} and {out_dir}.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be distinct integers in [0, 2**32)")
    if args.evaluate_only and not args.eval_command:
        parser.error("--evaluate-only requires --eval-command")
    if args.eval_command is not None:
        for placeholder in ("{predictions}", "{out_dir}"):
            if not any(placeholder in arg for arg in args.eval_command):
                parser.error(f"--eval-command requires {placeholder}")
    return args


def main():
    args = get_args()
    manifests = {name: str(_repo_path(getattr(args, name)))
                 for name in ("train_manifest", "val_manifest", "test_manifest")}
    if len(set(manifests.values())) != len(manifests):
        raise ValueError("Use distinct manifests for train, val and test")
    subset = Path(args.train_manifest).stem
    subset = subset[6:] if subset.startswith("train_") else subset
    runs_dir = _repo_path(args.runs_dir or f"runs/benchmark_{subset}")
    configs = {model: getattr(args, f"{model}_config") for model in args.models}
    jobs = build_jobs(configs, args.seeds, runs_dir, manifests, args.b0_python, args.b1_python)

    if not args.dry_run and not args.evaluate_only:
        for job in jobs:
            if job["run_dir"].exists():
                raise FileExistsError(f"Run already exists: {job['run_dir']}")
            for path in job["inputs"]:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing input for {job['model']}: {path}")

    for job in jobs:
        if not args.evaluate_only:
            run_job(job, dry_run=args.dry_run)
        if args.eval_command:
            for split in dict.fromkeys(args.eval_splits):
                evaluate_job(job, split, args.eval_command, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
