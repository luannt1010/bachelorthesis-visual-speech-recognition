# Báo cáo tiến độ Thành viên 2 (Nguyễn Trí Anh) — Giai đoạn 1 & Thực nghiệm

**Nhánh triển khai:** `feat/t2-b0-pipeline` (đã merge PR #4) → `feat/t2-5-6-vit-and-b0-experiments`  
**Phạm vi:** Visual Frontend (`Conv3D2D` & `VideoViT`), BiGRU Encoder, Seq2Seq Wrapper, Training Engine và thực nghiệm `B0` / `P1` trên tập ViCocktail.

---

## 1. Tổng hợp trạng thái các task (`T2-1` → `T2-6`)

| Mã | Module / File đã tạo | Nội dung chính | Unit Test | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **T2-1** | `src/models/frontend/cnn_3d_2d.py` | `Conv3D2DFrontend`: Conv3D không gian–thời gian + 3 stage Residual 2D (`64 → 128 → 256`) + `AdaptiveAvgPool2d((1, 1))`, zero-mask frame padding, xuất `feats (B, T', 256)` và `out_lens (B,)`. | `tests/test_cnn_3d_2d.py` | Hoàn thành |
| **T2-2** | `src/models/encoder/bigru_encoder.py` | `BiGRUEncoder`: BiGRU 2 tầng, `hidden_size=128`/chiều (`D_enc=256`), dùng `pack_padded_sequence` / `pad_packed_sequence`, xuất `enc_out (B, T', 256)` và `enc_mask (B, T')` (`True` = hợp lệ, `False` = padding). | `tests/test_bigru_encoder.py` | Hoàn thành |
| **T2-3** | `src/models/vsr_seq2seq.py` | `VSRSeq2Seq` + `build_vsr_seq2seq`: lắp ghép `Frontend` + `Encoder` + `Decoder` từ config YAML; hỗ trợ `B0-G`, `B0-L`, `P0` (`ConformerEncoder`) và `P1` (`VideoViTFrontend`); cài `forward()` và `greedy_decode()`. | `tests/test_vsr_seq2seq.py` | Hoàn thành |
| **T2-4** | `src/train/trainer.py`<br>`src/train/config_io.py`<br>`scripts/train_b0.py`<br>`configs/b0_gru.yaml`<br>`configs/b0_lstm.yaml` | Vòng train `VSRTrainer` dùng `CrossEntropyLoss(ignore_index=pad_id)`, AMP (`autocast` + `GradScaler`), gradient accumulation, gradient clipping; tích hợp `seed_everything`, `profile_phase`, `write_json`/`write_jsonl`; lưu `best.pt`, `history.json`, `config.yaml`, `predictions_*.jsonl`, `resource.json`. | `tests/test_trainer_b0.py` | Hoàn thành |
| **T2-5** | Chạy thực nghiệm `B0-G` & `B0-L` | Đã hoàn tất `overfit_16` (`B0-G`) và đo tốc độ/VRAM `pilot 1h` trên RTX 3060 để chốt `batch_size=4, grad_accum_steps=2`; sẵn sàng chạy benchmark dài `1h` và `5h` (`run_multiseed.py` + `evaluate.py` + `aggregate_benchmark.py`). | `scripts/train_b0.py` | Đang thực nghiệm |
| **T2-6** | `src/models/frontend/video_vit.py`<br>`configs/p1_vit_conformer.yaml` | `VideoViTFrontend`: tubelet Conv3D + spatial Transformer (`cls`/`mean` pooling, nội suy `pos_embed` khi đổi kích thước không gian), lắp drop-in vào `VSRSeq2Seq` cùng `ConformerEncoder` + `RNNDecoder`; đã kiểm chứng chạy thực tế `overfit_16` trên RTX 3060. | `tests/test_video_vit.py` | Hoàn thành (code + test + GPU check) |

### Kết quả kiểm thử
* Chạy toàn bộ bộ unit test (`python -m unittest discover -s tests -v`): **107/107 PASS** (`skipped=3` smoke-test cần checkpoint thực tế bên ngoài).
* Đã kiểm thử giả lập môi trường CI không cài `PyYAML` (chỉ có `numpy` và `torch` như `.github/workflows/ci.yml`): pass nhờ bộ đọc/ghi YAML dự phòng trong `src/train/config_io.py`.

### Lưu ý kỹ thuật cho Tech Leader khi review
1. **Quy ước `enc_mask`:** `BiGRUEncoder` xuất `BoolTensor` với `True` = bước hợp lệ, `False` = padding, khớp trực tiếp với `AdditiveAttention` và `RNNDecoder`.
2. **Đường dẫn `ConformerEncoder`:** Hiện file đang nằm ở `src/models/decoder/conformer_encoder.py` (khác với `src/models/encoder/conformer_encoder.py` trong `TASK_P1.md`). `src/models/vsr_seq2seq.py` đã hỗ trợ import tự động từ cả 2 vị trí để tránh vỡ code nếu sau này di chuyển file.
3. **Lưu ý nhỏ ở `RNNDecoder` (`src/models/decoder/rnn_decoder.py`, dòng 28):** `_type = nn.GRU if cell_type == "gru" else nn.LSTM` so sánh `cell_type` gốc thay vì `self.cell_type`; `build_decoder` đã chuẩn hóa `.lower()` trước khi truyền vào để tránh nhầm cell khi viết hoa trong config.

---

## 2. Kết quả thực nghiệm ban đầu trên RTX 3060 (12 GB)

### 2.1. Kiểm tra khả năng học trên tập nhỏ (`overfit_16.tsv`, 16 clip)

| Cấu hình | Batch / Accum | Epochs | LR | Loss đầu → cuối | WER / CER (`train`) | Peak VRAM | Thời gian train | Params |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **B0-G** (`Conv3D2D + BiGRU + GRU`) | `4 / 1` | 80 | `1e-3` | `4.1736 → 0.1074` | `0.6552 / 0.5275` | `2,098 MB` | `148.3s` | `2,821,440` |
| **P1** (`VideoViT + Conformer + GRU`) | `4 / 1` | 50 | `5e-4` | `4.1046 → 1.3017` | `3.3990 / 3.4557` | `7,746 MB` | `177.6s` | `10,360,960` |

### 2.2. Đo tốc độ & VRAM trên `pilot 1h` (`train_1h.tsv` 839 clip + `val.tsv` 1,341 clip)

| Cấu hình thử (`B0-G`) | Batch / Accum | Effective BS | Thời gian / 1 epoch | `val_loss` (Epoch 1) | Peak VRAM | Nhận xét |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline YAML cũ | `1 / 8` | 8 | `398.4s` | `2.5628` | ~`3,130 MiB` *(nvidia-smi)* | Quá chậm do overhead vòng lặp theo từng clip |
| **Chốt cho B0** | `4 / 2` | 8 | **`211.1s`** | **`2.4842`** | **`2,425 MB`** | Nhanh gần gấp đôi, giữ nguyên effective batch size; `val infer_sec = 217.0s` |
| Thử tối đa | `8 / 1` | 8 | > `300s` *(hủy)* | — | `12,082 / 12,288 MiB` | Tràn sang RAM hệ thống (WDDM thrashing) → loại |

*Với `P1` (`VideoViTFrontend`), do `batch_size=4` đã dùng `7,746 MB` trên `overfit_16` (max `T=318`), `configs/p1_vit_conformer.yaml` được chốt ở **`batch_size=2, grad_accum_steps=4`** (effective batch size = 8) để an toàn dưới ngưỡng 12 GB.*

### 2.3. Lệnh chạy thực nghiệm dài (`1h` / `5h`) & ước tính thời gian

* **Pilot `1h` (`30 epoch`, ước tính ~1.8 giờ/model, ~3.6 giờ cho cả `B0-G` + `B0-L`):**
  ```powershell
  python scripts/run_multiseed.py --models b0_gru b0_lstm --seeds 42 --train-manifest data/manifests/train_1h.tsv --runs-dir runs/pilot_1h --eval-splits val test --eval-command python -m scripts.evaluate --predictions "{predictions}" --out-dir "{out_dir}"
  python scripts/aggregate_benchmark.py --runs-dir runs/pilot_1h --split val
  python scripts/aggregate_benchmark.py --runs-dir runs/pilot_1h --split test
  ```
* **Benchmark `5h` (`30 epoch`, ước tính ~4 giờ/model, ~8 giờ cho cả `B0-G` + `B0-L`, phù hợp chạy qua đêm):**
  ```powershell
  python scripts/run_multiseed.py --models b0_gru b0_lstm --seeds 42 --train-manifest data/manifests/train_5h.tsv --runs-dir runs/benchmark_5h --eval-splits val test --eval-command python -m scripts.evaluate --predictions "{predictions}" --out-dir "{out_dir}"
  python scripts/aggregate_benchmark.py --runs-dir runs/benchmark_5h --split val
  python scripts/aggregate_benchmark.py --runs-dir runs/benchmark_5h --split test
  ```

---

## 3. Lệnh kiểm tra nhanh cho reviewer

```bash
# 1. Chạy toàn bộ unit test
python -m unittest discover -s tests -v

# 2. Chạy smoke-test vòng huấn luyện B0 và P1 không cần dữ liệu thật
python scripts/train_b0.py --config configs/b0_gru.yaml --dummy --epochs 2 --device cpu
python scripts/train_b0.py --config configs/p1_vit_conformer.yaml --dummy --epochs 2 --device cpu
```
