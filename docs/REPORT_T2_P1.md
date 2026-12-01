# Báo cáo tiến độ Thành viên 2 (Nguyễn Trí Anh) — Giai đoạn 1

**Nhánh triển khai:** `feat/t2-b0-pipeline`  
**Phạm vi:** Visual Frontend, BiGRU Encoder, Seq2Seq Wrapper và Training Engine cho baseline `B0` (`B0-G` / `B0-L`).

---

## 1. Các task đã hoàn thành (`T2-1` → `T2-4`)

| Mã | Module / File đã tạo | Nội dung chính | Unit Test | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **T2-1** | `src/models/frontend/cnn_3d_2d.py` | `Conv3D2DFrontend`: Conv3D không gian–thời gian + 3 stage Residual 2D (`64 → 128 → 256`) + `AdaptiveAvgPool2d((1, 1))`, zero-mask frame padding, xuất `feats (B, T', 256)` và `out_lens (B,)`. | `tests/test_cnn_3d_2d.py` | Hoàn thành |
| **T2-2** | `src/models/encoder/bigru_encoder.py` | `BiGRUEncoder`: BiGRU 2 tầng, `hidden_size=128`/chiều (`D_enc=256`), dùng `pack_padded_sequence` / `pad_packed_sequence`, xuất `enc_out (B, T', 256)` và `enc_mask (B, T')` (`True` = hợp lệ, `False` = padding). | `tests/test_bigru_encoder.py` | Hoàn thành |
| **T2-3** | `src/models/vsr_seq2seq.py` | `VSRSeq2Seq` + `build_vsr_seq2seq`: lắp ghép `Frontend` + `Encoder` + `Decoder` từ config YAML; hỗ trợ `B0-G`, `B0-L`, `P0` (`ConformerEncoder`) và mở sẵn cổng `P1` (`video_vit`); cài `forward()` (teacher forcing) và `greedy_decode()`. | `tests/test_vsr_seq2seq.py` | Hoàn thành |
| **T2-4** | `src/train/trainer.py`<br>`src/train/config_io.py`<br>`scripts/train_b0.py`<br>`configs/b0_gru.yaml`<br>`configs/b0_lstm.yaml` | Vòng train `VSRTrainer` dùng `CrossEntropyLoss(ignore_index=pad_id)`, `batch_size=1`, AMP (`autocast` + `GradScaler`), gradient accumulation, gradient clipping; tích hợp `seed_everything`, `profile_phase`, `write_json`/`write_jsonl` từ `src/utils/`; lưu `best.pt`, `config.yaml`, `predictions_val.jsonl`, `predictions_test.jsonl`, `resource.json`; có chế độ `--dummy` smoke-test giảm loss. | `tests/test_trainer_b0.py` | Hoàn thành |

### Kết quả kiểm thử
* Chạy toàn bộ bộ unit test (`python -m unittest discover -s tests -v`): **48/48 PASS** (35 test hiện có của repo + 13 test mới).
* Đã kiểm thử giả lập môi trường CI không cài `PyYAML` (chỉ có `numpy` và `torch` như `.github/workflows/ci.yml`): **48/48 PASS** nhờ bộ đọc/ghi YAML dự phòng trong `src/train/config_io.py`.

### Lưu ý kỹ thuật cho Tech Leader khi review
1. **Quy ước `enc_mask`:** `BiGRUEncoder` xuất `BoolTensor` với `True` = bước hợp lệ, `False` = padding, khớp trực tiếp với `AdditiveAttention` và `RNNDecoder`.
2. **Đường dẫn `ConformerEncoder`:** Hiện file đang nằm ở `src/models/decoder/conformer_encoder.py` (khác với `src/models/encoder/conformer_encoder.py` trong `TASK_P1.md`). `src/models/vsr_seq2seq.py` đã hỗ trợ import tự động từ cả 2 vị trí để tránh vỡ code nếu sau này di chuyển file.
3. **Lưu ý nhỏ ở `RNNDecoder` (`src/models/decoder/rnn_decoder.py`, dòng 28):** `_type = nn.GRU if cell_type == "gru" else nn.LSTM` so sánh `cell_type` gốc thay vì `self.cell_type`; `build_decoder` đã chuẩn hóa `.lower()` trước khi truyền vào để tránh nhầm cell khi viết hoa trong config.

---

## 2. Các task chưa hoàn thành & phụ thuộc từ thành viên khác

| Mã | Giai đoạn | Công việc | Phụ thuộc cần chờ từ đồng đội |
| :--- | :--- | :--- | :--- |
| **T2-5** | Giai đoạn đầu (Mốc 1 & 2) | Chạy thực nghiệm `B0-G` & `B0-L` trên `overfit_16.tsv` → `pilot 1h` → benchmark `5h` (và `10h` nếu đủ tài nguyên); xuất `best.pt`, `predictions_test.jsonl`, `resource.json`. | Chờ **TV1 (Nguyễn Đức Anh)** hoàn thành: `T1-2` (bộ manifest `.tsv`), `T1-3` (ROI môi `.npy`), `T1-4` (`CharTokenizer` + `vocab.json`), `T1-5` (`VSRDataset` + `collate_fn`). Sau khi chạy sẽ bàn giao kết quả cho **TV1 (`T1-6`)** chấm WER/CER và **TV3 (`T3-6`)** tổng hợp bảng chốt decoder. |
| **T2-6** | Giai đoạn sau (Mốc 3 — `P1`) | Code `VideoViTFrontend` (`src/models/frontend/video_vit.py`) và cấu hình `configs/p1_vit_conformer.yaml`, chạy benchmark nhánh `P1`. | Cần kết quả benchmark `B0` chốt decoder (`GRU` hay `LSTM`) và kết quả đối chứng `P0` (`ConformerEncoder`) từ **TV3 (Nguyễn Thành Luân)** để cấu hình `P1` đúng decoder đã chọn và so sánh công bằng với `P0`. |

---

## 3. Lệnh kiểm tra nhanh cho reviewer

```bash
# 1. Chạy toàn bộ unit test
python -m unittest discover -s tests -v

# 2. Chạy smoke-test vòng huấn luyện B0 không cần dữ liệu thật
python scripts/train_b0.py --config configs/b0_gru.yaml --dummy --epochs 2 --device cpu
```
