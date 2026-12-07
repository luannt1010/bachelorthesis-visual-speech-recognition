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
| **T2-5** | Chạy thực nghiệm `B0-G` & `B0-L` | Đã hoàn tất đầy đủ chuỗi `overfit_16` → `pilot 1h` → `benchmark 5h` (`B0-G` và `B0-L`, `seed=42`, `bs=4, acc=2`, 30 epoch) trên RTX 3060; đã xuất đủ `best.pt`, `predictions_*.jsonl`, `resource.json`, `eval_report.json` và bảng tổng hợp `summary_val.md`/`summary_test.md` chốt decoder `GRU`. | `scripts/train_b0.py` | Hoàn thành |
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

### 2.3. Kết quả `Pilot 1h` (`B0-G` vs `B0-L`, `train_1h.tsv`, 30 epoch, `seed=42`, `bs=4, acc=2`)

| Cấu hình | Params | `train_loss` (E1→E30) | `val_loss` (E1→E30) | `val` WER / CER | `test` WER / CER | Peak VRAM | Train (s) | Infer `val`/`test` (ms/clip) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-G** (`GRU`) | `2,821,440` | `3.1054 → 1.2822` | `2.4841 → 1.4737` | **`2.6933` / `2.2984`** | **`2.7600` / `2.3935`** | **`2,439.5 MiB`** | **`5,020.3s`** (~84p) | **`110.87` / `114.31`** |
| **B0-L** (`LSTM`) | `3,117,376` | `3.3508 → 1.5551` | `2.9052 → 1.5749` | `3.2985` / `2.8505` | `3.0754` / `2.6252` | `2,656.8 MiB` | `6,404.6s` (~107p) | `178.20` / `132.93` |

* **Nhận xét & chốt decoder trên `val`:** Cả 2 cấu hình giảm loss đều đến hết epoch 30 (`best_epoch=30`). **`B0-G` (`GRU`)** vượt trội `B0-L` (`LSTM`) trên cả `val` lẫn `test`, nhẹ hơn và train nhanh hơn (~84 phút vs ~107 phút) → giữ `cell_type: gru` cho `P1` (`configs/p1_vit_conformer.yaml`).

### 2.4. Kết quả `Benchmark 5h` (`B0-G` vs `B0-L`, `train_5h.tsv` — 5.03 giờ, 30 epoch, `seed=42`, `bs=4, acc=2`)

| Cấu hình | Params | `best_val_loss` (epoch) | `val` WER / CER | `test` WER / CER | S / D / I (`test`) | Peak VRAM | Train (s) | Infer `test` (ms/clip) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-G** (`GRU`) | `2,821,440` | **`1.2885`** (E25) | **`2.5592` / `2.1751`** | **`2.6988` / `2.2870`** | `28,093 / 111 / 53,005` | **`2,699.9 MiB`** | **`16,135.9s`** (~4.5h) | **`115.26`** |
| **B0-L** (`LSTM`) | `3,117,376` | `1.3279` (E30) | `2.9144` / `2.4634` | `2.9837` / `2.5135` | `29,108 / 36 / 60,638` | `2,879.7 MiB` | `17,107.0s` (~4.8h) | `141.41` |

* **Tiến bộ từ `1h` → `5h`:** Cả 2 cấu hình đều cải thiện rõ rệt (`val_loss` của `B0-G`: `1.4737 → 1.2885`, `B0-L`: `1.5749 → 1.3279`; `val` WER của `B0-G`: `2.6933 → 2.5592`, `B0-L`: `3.2985 → 2.9144`).
* **Chốt decoder cho `P0` & `P1`:** Trên cả `1h` và `5h`, **`B0-G` (`GRU`) thắng `B0-L` (`LSTM`) toàn diện** (WER/CER thấp hơn, ít tham số hơn, VRAM thấp hơn, train & suy luận nhanh hơn) → giữ `cell_type: gru` trong `configs/p1_vit_conformer.yaml`.
* **Phân tích lỗi chính trên `test` (`1,167` clip):** `964/1,167` (82.6%) dự đoán của `B0-G` và `1,104/1,167` (94.6%) của `B0-L` chạm ngưỡng `max_decode_len=320` (độ dài dự đoán trung bình `289.6–308.0` ký tự so với `107.4` ký tự tham chiếu) do kiến trúc RNN seq2seq thuần + `greedy_decode` mức ký tự bị lặp cụm từ phổ biến, làm lỗi chèn `I` chiếm phần lớn tổng lỗi. Đây là cơ sở thực nghiệm để chuyển sang nhánh `P0` (`ConformerEncoder`) và `P1` (`VideoViTFrontend`).

### 2.5. Lệnh tái lập thực nghiệm `5h`

```powershell
python -m scripts.train_b0 --config configs/b0_gru.yaml --train-manifest data/manifests/train_5h.tsv --seed 42 --runs-dir runs/benchmark_5h
python -m scripts.evaluate --predictions runs/benchmark_5h/b0_gru_seed42/predictions_val.jsonl --out-dir runs/benchmark_5h/b0_gru_seed42/eval/val
python -m scripts.evaluate --predictions runs/benchmark_5h/b0_gru_seed42/predictions_test.jsonl --out-dir runs/benchmark_5h/b0_gru_seed42/eval/test

python -m scripts.train_b0 --config configs/b0_lstm.yaml --train-manifest data/manifests/train_5h.tsv --seed 42 --runs-dir runs/benchmark_5h
python -m scripts.evaluate --predictions runs/benchmark_5h/b0_lstm_seed42/predictions_val.jsonl --out-dir runs/benchmark_5h/b0_lstm_seed42/eval/val
python -m scripts.evaluate --predictions runs/benchmark_5h/b0_lstm_seed42/predictions_test.jsonl --out-dir runs/benchmark_5h/b0_lstm_seed42/eval/test

python -m scripts.aggregate_benchmark --runs-dir runs/benchmark_5h --split val
python -m scripts.aggregate_benchmark --runs-dir runs/benchmark_5h --split test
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
