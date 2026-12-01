import argparse
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from src.utils.seed import seed_everything
from src.utils.profiler import profile_phase
from src.utils.io import write_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]

class InferB1:
    def __init__(self, cfg_path: str, device="cpu", seed=42):
        from src.models.b1_avhubert.infer_wrapper import InferAVHuBert
        self.wrapper = InferAVHuBert(cfg_path, device)
        self.seed = seed
        seed_everything(seed)

    def preidct(self, manifest_path: str, out_dir: str):
        df = pd.read_csv(manifest_path, sep="\t", dtype=str, keep_default_na=False)
        roi_paths = df['roi_path']
        ids = df['id']
        trans = df['transcript']
        splits = df['split']
        split_names = set(splits)
        if len(split_names) != 1 or not split_names <= {"train", "val", "test"}:
            raise ValueError("Manifest must contain clips from one train, val, or test split")
        split_name = split_names.pop()

        predictions = []
        for roi, idd, tran, split in zip(roi_paths, ids, trans, splits):
            roi = np.load(roi, allow_pickle=False)
            with profile_phase(self.wrapper.device) as stats:
                hyp = self.wrapper.predict_roi(roi)
            predictions.append({
                "id": idd,
                "ref": tran,
                "hyp": hyp,
                "split": split,
                "infer_ms": stats["elapsed_sec"] * 1000,
                "peak_vram_mb": stats["peak_vram_mb"]
            })

        out_dir = Path(out_dir)
        fields = ("id", "ref", "hyp", "infer_ms")
        rows = [{field: row[field] for field in fields} for row in predictions]
        write_jsonl(out_dir / f"predictions_{split_name}.jsonl", rows)

        peak_vram_mb = max(
            (row["peak_vram_mb"] for row in predictions if row["peak_vram_mb"] is not None),
            default=None,
        )
        resource = {
            "infer_sec": sum(row["infer_ms"] for row in predictions) / 1000,
            "peak_vram_mb": peak_vram_mb,
            "params": sum(
                param.numel()
                for model in self.wrapper.models
                for param in model.parameters()
            ),
            "train_sec": 0.0,
            "preprocess_sec": None,
        }
        write_json(out_dir / "resource.json", resource)

        run_config = dict(self.wrapper.config)
        run_config.update(
            seed=self.seed,
            device=str(self.wrapper.device),
            manifest_path=str(manifest_path),
            split=split_name,
        )
        with (out_dir / "config.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(run_config, file, sort_keys=False)

        return predictions


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=ROOT)
    parser.add_argument("--cfg_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = get_args()
    infer_b1 = InferB1(args.cfg_path, args.device, args.seed)
    infer_b1.preidct(args.manifest_path, args.out_dir)

if __name__ == "__main__":
    main()
