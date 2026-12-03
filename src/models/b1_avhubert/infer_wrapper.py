from argparse import Namespace
from pathlib import Path
import torch
import yaml

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)
    return content


class InferAVHuBert:
    def __init__(self, cfg_path: str, device=None):
        from fairseq import checkpoint_utils, utils

        self.config = load_config(cfg_path)
        user_dir = str(Path(self.config["avhubert_user_dir"]).resolve())
        utils.import_user_module(Namespace(user_dir=user_dir))
        self.device = torch.device(device if device is not None else self.config.get("device", "cpu"))
        self.models, _, self.task = checkpoint_utils.load_model_ensemble_and_task(
            [self.config["checkpoint_path"]]
        )
        for model in self.models:
            model.to(self.device).eval()
        self.generator = self.task.build_generator(
            self.models, Namespace(**self.config["generation"])
        )
        self.dictionary = self.task.target_dictionary
        self.tokenizer = self.task.s2s_tokenizer

    @torch.no_grad()
    def predict_roi(self, roi) -> str:
        if roi.ndim != 3 or roi.shape[1:] != (96, 96):
            raise ValueError(f"Expected ROI shape (T, 96, 96), got {roi.shape}")
        if roi.dtype.name != "uint8" or roi.shape[0] == 0:
            raise ValueError("Expected a non-empty uint8 ROI")
        cfg = self.task.cfg
        crop_size = cfg.image_crop_size
        offset = (96 - crop_size) // 2
        cropped = roi[:, offset:offset + crop_size, offset:offset + crop_size]

        frames = torch.tensor(cropped, dtype=torch.float32, device=self.device)
        frames = (frames / 255.0 - cfg.image_mean) / cfg.image_std
        video = frames.unsqueeze(0).unsqueeze(0)
        sample = {
            "net_input": {
                "source": {"video": video, "audio": None},
                "padding_mask": torch.zeros(
                    (1, roi.shape[0]), dtype=torch.bool, device=self.device
                ),
            }
        }
        hypotheses = self.task.inference_step(self.generator, self.models, sample)
        tokens = hypotheses[0][0]["tokens"].cpu()

        ignored = self.generator.symbols_to_strip_from_output | {self.dictionary.pad()}
        pieces = self.dictionary.string(tokens, extra_symbols_to_ignore=ignored)
        return self.tokenizer.decode(pieces).strip()
