"""Script huấn luyện baseline B0-G (GRU) và B0-L (LSTM) từ file YAML (T2-4).

Ví dụ chạy smoke-test bằng dữ liệu giả lập (chưa cần dataset từ TV1):
    python scripts/train_b0.py --config configs/b0_gru.yaml --dummy --epochs 2

Ví dụ chạy với dữ liệu thật sau khi TV1 hoàn thiện T1-4 và T1-5:
    python scripts/train_b0.py --config configs/b0_gru.yaml --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

# Bảo đảm import được gói `src` khi gọi trực tiếp `python scripts/train_b0.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torch.utils.data import DataLoader

from src.models.vsr_seq2seq import build_vsr_seq2seq
from src.train.config_io import load_yaml
from src.train.trainer import TrainConfig, VSRTrainer, build_dummy_dataloader
from src.utils.seed import seed_everything


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train VSR B0 baseline (GRU or LSTM decoder)."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (e.g. configs/b0_gru.yaml).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Override experiment.name.",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override number of training epochs."
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override train batch_size."
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Override train grad_accum_steps.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument(
        "--max-decode-len",
        type=int,
        default=None,
        help="Override train max_decode_len.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device ('auto', 'cpu', 'cuda', 'cuda:0', ...).",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help="Override root directory where runs/<exp_name>_seed<S>/ is written.",
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        default=None,
        help="Override data.train_manifest.",
    )
    parser.add_argument(
        "--val-manifest",
        type=str,
        default=None,
        help="Override data.val_manifest.",
    )
    parser.add_argument(
        "--test-manifest",
        type=str,
        default=None,
        help="Override data.test_manifest.",
    )
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Skip validation split evaluation and prediction export.",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="Skip test split prediction export.",
    )
    parser.add_argument(
        "--eval-train",
        action="store_true",
        help="Export predictions_train.jsonl on the train manifest after training.",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Run with synthetic DummyVSRDataset (no external data needed).",
    )
    parser.add_argument(
        "--dummy-samples",
        type=int,
        default=4,
        help="Number of synthetic clips when --dummy is set.",
    )
    return parser.parse_args(argv)


def _load_real_components(
    cfg: dict[str, Any],
    *,
    skip_val: bool = False,
    skip_test: bool = False,
    eval_train: bool = False,
) -> tuple[
    dict[str, Any],
    DataLoader,
    DataLoader | None,
    DataLoader | None,
    DataLoader | None,
    Any,
]:
    """Nạp tokenizer và DataLoader thật từ module T1-4 / T1-5 của Thành viên 1."""
    try:
        from src.data.dataset import VSRDataset, collate_fn
        from src.data.tokenizer import CharTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Không tìm thấy module dữ liệu thật (src/data/tokenizer.py, src/data/dataset.py) "
            "của Thành viên 1 (T1-4, T1-5). Dùng cờ --dummy để kiểm tra pipeline huấn luyện trước."
        ) from exc

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    vocab_path = data_cfg.get("vocab_path")
    if not vocab_path or not Path(vocab_path).exists():
        raise FileNotFoundError(f"Vocab file not found: {vocab_path}")

    tokenizer = CharTokenizer.load(vocab_path)
    vocab_meta = {
        "vocab_size": len(tokenizer),
        "pad_id": tokenizer.pad_id,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
    }

    batch_size = int(train_cfg.get("batch_size", 1))
    num_workers = int(data_cfg.get("num_workers", 0))

    train_manifest = data_cfg["train_manifest"]
    train_ds = VSRDataset(train_manifest, tokenizer=tokenizer, split="train")
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    train_eval_loader = None
    if eval_train:
        train_eval_ds = VSRDataset(
            train_manifest, tokenizer=tokenizer, split="train", hflip_prob=0.0
        )
        train_eval_loader = DataLoader(
            train_eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    val_loader = None
    val_manifest = data_cfg.get("val_manifest")
    if not skip_val and val_manifest and Path(val_manifest).exists():
        val_ds = VSRDataset(val_manifest, tokenizer=tokenizer, split="val")
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    test_loader = None
    test_manifest = data_cfg.get("test_manifest")
    if not skip_test and test_manifest and Path(test_manifest).exists():
        test_ds = VSRDataset(test_manifest, tokenizer=tokenizer, split="test")
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    return vocab_meta, train_loader, val_loader, test_loader, train_eval_loader, tokenizer.decode


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    cfg = load_yaml(args.config)

    exp_cfg = cfg.setdefault("experiment", {})
    data_cfg = cfg.setdefault("data", {})
    train_cfg_dict = cfg.setdefault("train", {})

    if args.seed is not None:
        exp_cfg["seed"] = args.seed
    if args.exp_name is not None:
        exp_cfg["name"] = args.exp_name
    if args.epochs is not None:
        train_cfg_dict["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg_dict["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        train_cfg_dict["grad_accum_steps"] = args.grad_accum_steps
    if args.lr is not None:
        train_cfg_dict["lr"] = args.lr
    if args.max_decode_len is not None:
        train_cfg_dict["max_decode_len"] = args.max_decode_len
    if args.device is not None:
        train_cfg_dict["device"] = args.device
    if args.runs_dir is not None:
        exp_cfg["runs_dir"] = args.runs_dir
    if args.train_manifest is not None:
        data_cfg["train_manifest"] = args.train_manifest
        exp_cfg["trained_data"] = Path(args.train_manifest).stem
    if args.val_manifest is not None:
        data_cfg["val_manifest"] = args.val_manifest
    if args.test_manifest is not None:
        data_cfg["test_manifest"] = args.test_manifest

    seed = int(exp_cfg.get("seed", 42))
    deterministic = bool(exp_cfg.get("deterministic", True))
    seed_everything(seed=seed, deterministic=deterministic)

    exp_name = str(exp_cfg.get("name", "b0_exp"))
    runs_dir = Path(exp_cfg.get("runs_dir", "runs"))
    run_dir = runs_dir / f"{exp_name}_seed{seed}"

    if args.dummy:
        vocab_meta = {"vocab_size": 32, "pad_id": 0, "bos_id": 1, "eos_id": 2}
        batch_size = int(train_cfg_dict.get("batch_size", 1))
        train_loader = build_dummy_dataloader(
            num_samples=args.dummy_samples,
            batch_size=batch_size,
            seed=seed,
            **vocab_meta,
        )
        val_loader = (
            None
            if args.no_val
            else build_dummy_dataloader(
                num_samples=max(1, args.dummy_samples // 2),
                batch_size=batch_size,
                seed=seed + 1,
                **vocab_meta,
            )
        )
        test_loader = (
            None
            if args.no_test
            else build_dummy_dataloader(
                num_samples=max(1, args.dummy_samples // 2),
                batch_size=batch_size,
                seed=seed + 2,
                **vocab_meta,
            )
        )
        train_eval_loader = train_loader if args.eval_train else None
        decode_fn = None
    else:
        vocab_meta, train_loader, val_loader, test_loader, train_eval_loader, decode_fn = (
            _load_real_components(
                cfg,
                skip_val=args.no_val,
                skip_test=args.no_test,
                eval_train=args.eval_train,
            )
        )

    model = build_vsr_seq2seq(cfg.get("model", {}), **vocab_meta)
    trainer = VSRTrainer(
        model=model,
        pad_id=vocab_meta["pad_id"],
        bos_id=vocab_meta["bos_id"],
        eos_id=vocab_meta["eos_id"],
        run_dir=run_dir,
        train_cfg=TrainConfig.from_mapping(train_cfg_dict),
        full_config=cfg,
        decode_fn=decode_fn,
    )

    summary = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_eval_loader=train_eval_loader,
    )
    print(
        f"[{exp_name}] Done | run_dir={run_dir} | best_epoch={summary['best_epoch']} "
        f"| best_metric={summary['best_metric']:.4f} | params={summary['resource']['params']}"
    )
    return summary


if __name__ == "__main__":
    main()
