"""Kiểm tra checkpoint AV-HuBERT trước khi dùng làm ``encoder_checkpoint`` cho fine-tune B1.

``finetune_b1.py`` cần bản **tự giám sát** (clean-pretrain, chưa fine-tune, không có
decoder), ví dụ ``base_lrs3_iter5.pt``. Bản đã fine-tune cho VSR (ví dụ
``base_lrs3_30h.pt``) có decoder và dùng cho ``infer_b1.py``, không dùng để fine-tune lại.

Script in kích thước, sha256, tên model trong cfg, cấu hình encoder, số tham số và
kết luận ``SSL pretrain`` / ``fine-tuned``; trả mã 1 khi checkpoint không phải SSL.

Tải checkpoint (license AV-HuBERT của Meta: chỉ dùng cho nghiên cứu phi thương mại,
xem https://facebookresearch.github.io/av_hubert/)::

    python -m scripts.check_ssl_ckpt --download base_lrs3_iter5.pt --accept-avhubert-license
    python -m scripts.check_ssl_ckpt checkpoints/base_lrs3_iter5.pt

Chạy trong môi trường ``avhubert`` (cần ``omegaconf`` để đọc cfg trong checkpoint).
``torch.load`` ở đây dùng ``weights_only=False`` vì checkpoint Fairseq lưu cả cfg:
chỉ chạy với file tải từ nguồn tin cậy.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_BASE = "https://dl.fbaipublicfiles.com/avhubert/model"
SSL_CHECKPOINTS = {
    "base_lrs3_iter5.pt": f"{_BASE}/lrs3/clean-pretrain/base_lrs3_iter5.pt",
    "large_lrs3_iter5.pt": f"{_BASE}/lrs3/clean-pretrain/large_lrs3_iter5.pt",
    "base_vox_iter5.pt": f"{_BASE}/lrs3_vox/clean-pretrain/base_vox_iter5.pt",
    "large_vox_iter5.pt": f"{_BASE}/lrs3_vox/clean-pretrain/large_vox_iter5.pt",
}


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get(mapping, key, default=None):
    if mapping is None:
        return default
    try:
        value = mapping.get(key, default)
    except AttributeError:
        value = getattr(mapping, key, default)
    return default if value is None else value


def describe_state(state: dict, model_cfg) -> dict:
    """Phân loại checkpoint từ tên tham số và cfg của model."""
    keys = list(state)
    name = str(_get(model_cfg, "_name", "") or "")
    has_decoder = any(k.startswith("decoder.") for k in keys)
    wrapped_encoder = any(k.startswith("encoder.w2v_model.") for k in keys)
    ssl_head = any(k.startswith(("label_embs_concat", "final_proj.")) for k in keys)
    finetuned = has_decoder or wrapped_encoder or "seq2seq" in name or "ctc" in name
    params = sum(int(v.numel()) for v in state.values() if hasattr(v, "numel"))
    encoder_params = sum(
        int(v.numel()) for k, v in state.items() if hasattr(v, "numel") and not k.startswith("decoder.")
    )
    return {
        "model_name": name,
        "kind": "fine-tuned" if finetuned else ("SSL pretrain" if ssl_head else "unknown"),
        "has_decoder": has_decoder,
        "has_ssl_head": ssl_head,
        "encoder_layers": _get(model_cfg, "encoder_layers"),
        "encoder_embed_dim": _get(model_cfg, "encoder_embed_dim"),
        "params": params,
        "encoder_params": encoder_params,
    }


def inspect_checkpoint(path: Path) -> dict:
    import torch

    # PyTorch < 1.13 (env ``avhubert``) chưa có tham số ``weights_only``.
    kwargs = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    checkpoint = torch.load(str(path), map_location="cpu", **kwargs)
    cfg = checkpoint.get("cfg")
    if cfg is None and checkpoint.get("args") is not None:
        cfg = {"model": vars(checkpoint["args"])}
    model_cfg = _get(cfg, "model")
    info = describe_state(checkpoint["model"], model_cfg)
    task_cfg = _get(cfg, "task")
    info.update(
        file=str(path),
        size_mb=round(path.stat().st_size / 2**20, 1),
        sha256=sha256sum(path),
        task_modalities=list(_get(task_cfg, "modalities", []) or []),
    )
    return info


def download(name: str, target_dir: Path) -> Path:
    url = SSL_CHECKPOINTS[name]
    target = target_dir / name
    if target.is_file():
        print(f"Đã có {target}", flush=True)
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(name + ".part")
    print(f"Tải {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "vsr-thesis-checkpoint-check"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        for chunk in iter(lambda: response.read(1 << 20), b""):
            out.write(chunk)
            done += len(chunk)
            if done % (200 << 20) < (1 << 20):
                print(f"  {done / 2**20:.0f}/{total / 2**20:.0f} MB", flush=True)
    if total and partial.stat().st_size != total:
        raise OSError(f"{url}: got {partial.stat().st_size} bytes, expected {total}")
    partial.replace(target)
    return target


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--download", choices=sorted(SSL_CHECKPOINTS), nargs="+", default=[])
    parser.add_argument("--accept-avhubert-license", action="store_true",
                        help="Xác nhận đã đọc và đồng ý license AV-HuBERT trước khi tải")
    parser.add_argument("--dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args(argv)
    if args.download and not args.accept_avhubert_license:
        parser.error("đọc license tại https://facebookresearch.github.io/av_hubert/ rồi thêm --accept-avhubert-license")
    if not args.checkpoints and not args.download:
        parser.error("cần ít nhất một checkpoint hoặc --download")

    paths = [download(name, ROOT / args.dir) for name in args.download] + list(args.checkpoints)
    exit_code = 0
    for path in paths:
        path = (ROOT / path).resolve()
        if not path.is_file():
            print(f"{path}: không tìm thấy", flush=True)
            exit_code = 1
            continue
        info = inspect_checkpoint(path)
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        if info["kind"] != "SSL pretrain":
            print(f"=> {path.name} KHÔNG phải checkpoint tự giám sát: không dùng làm encoder_checkpoint.")
            exit_code = 1
        else:
            print(f"=> {path.name} dùng được làm encoder_checkpoint cho finetune_b1.py.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
