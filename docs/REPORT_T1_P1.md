# Báo cáo tiến độ Thành viên 1 (Nguyễn Đức Anh) — Giai đoạn 1

**Nhánh triển khai:** `feat/t1-core-data-eval` (PR #8 đã merge) & `feat/t1-data-preprocess-manifests` (PR 2)  
**Phạm vi:** Chuẩn bị dữ liệu Phương án A, kiểm kê dữ liệu thô, sinh bộ manifest 8 cột chống rò rỉ speaker, trích xuất Lip ROI `(T, 96, 96)` @ 25 FPS + Visual QA, Tokenizer/Dataset và bộ chấm WER/CER thống nhất (`T1-1` → `T1-6`) theo `docs/TASK_P1.md` và `experiments/data_protocol.md`.

---

## 1. Các task đã hoàn thành (`T1-1` → `T1-6`)

| Mã | Module / File đã tạo | Nội dung chính | Unit Test | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **Option A Prep** | `scripts/prepare_option_a_data.py` | CLI `inspect-vicocktail`, `download-vicocktail` (mặc định bỏ 8 shard nhiễu `avvn-test_snr_*_interferer_*.tar`, tải `avvn-test-000000.tar` + shard `avvn-train-*.tar` theo `--target-train-hours` / `--max-train-shards`, bỏ qua tệp sẵn có) và `download-grid`; lazy-import `huggingface_hub`, `requests`, `tqdm`, `dotenv`. | `tests/test_t1_inspect_manifest.py` | Hoàn thành |
| **T1-1** | `scripts/inspect_data.py`<br>`src/data/sources.py` | Quét trực tiếp WebDataset `.tar` ViCocktail (bỏ `test_snr_*`), GRID (`.mpg`/`.mp4` + `.align`), LRS3 (`trainval/`, `test/`, bỏ `pretrain/`); phát hiện thiếu/rỗng nhãn, `num_frames <= 0`, vượt ngưỡng thời lượng, trùng `clip_id`, rò rỉ `speaker_id` giữa `train`/`val` và `test`, video hỏng (`--verify-decode` dùng OpenCV lazy-import); ghi `data/manifests/error_list.csv`. | `tests/test_t1_inspect_manifest.py` | Hoàn thành |
| **T1-2** | `scripts/build_manifest.py` | Sinh bộ `.tsv` đúng **8 cột** (`id`, `video_path`, `roi_path`, `num_frames`, `duration_sec`, `speaker_id`, `transcript`, `split`, UTF-8 LF); kiểm tra assertion trước khi ghi: 1 `split`/tệp, tách `val.tsv` bằng `--seed 42`, 0% giao `speaker_id` giữa `train`/`val`/`test`, tự loại nhóm `train` trùng `test`, tập con lồng nhau nghiêm ngặt `overfit_16.tsv ⊂ train_1h.tsv ⊂ train_5h.tsv ⊂ train_10h.tsv` (hỗ trợ `--hours 1 5 10 30`), văn bản 1 dòng `NFC` giữ dấu, đường dẫn POSIX tương đối từ gốc repo. | `tests/test_t1_inspect_manifest.py` | Hoàn thành |
| **T1-3** | `src/preprocess/__init__.py`<br>`src/preprocess/mouth_roi.py`<br>`scripts/extract_roi.py` | Chuẩn hóa đầu ra `.npy` grayscale `uint8`, shape `(T, 96, 96)`, `25.0 FPS`, khóa cứng `strip_audio=True`, `input_modality="visual_only"`. Hỗ trợ 2 nhánh: `precropped_lip_roi=True` (ViCocktail đọc bytes `.tar` qua `tar_path::member` hoặc `.mp4`) và `precropped_lip_roi=False` (GRID & Web Dashboard MVP: MediaPipe FaceMesh -> OpenCV Haar -> fallback thuần NumPy/YCrCb, nội suy tuyến tính & làm mượt hộp tọa độ khi mất mặt, căn chỉnh roll cơ bản, log `missing_face_ratio`). Tích hợp `--raw-root`, `--skip-existing`, `--update-manifest-frames`, `profile_phase` (`preprocess_stats.json`) và Visual QA (`qa_contact_sheet.png`, `qa_summary.json`). | `tests/test_t1_preprocess.py` | Hoàn thành |
| **T1-4** *(PR #8)* | `src/data/tokenizer.py` | `BaseTokenizer` & `CharTokenizer` xây từ điển từ `train`, thêm `PAD/BOS/EOS/UNK`, chuẩn Unicode `NFC` bảo toàn dấu tiếng Việt, `encode()`, `decode()`, lưu/nạp `vocab.json`. | `tests/test_t1_tokenizer.py` | Đã merge |
| **T1-5** *(PR #8)* | `src/data/dataset.py` | `VSRDataset` nạp manifest 8 cột & ROI `.npy` `(T, 96, 96)`, crop `88×88` (random crop + hflip đồng nhất theo thời gian khi train, center crop khi val/test), chuẩn hóa pixel và `collate_fn` trả 5 tensor chuẩn mục 1.3. | `tests/test_t1_dataset.py` | Đã merge |
| **T1-6** *(PR #8)* | `src/eval/metrics.py`<br>`scripts/evaluate.py` | Chuẩn hóa văn bản `NFC` dùng chung, Levenshtein tính WER/CER/S/D/I toàn tập không bỏ mẫu rỗng, xuất `eval_report.json` và `error_samples.jsonl` khớp `aggregate_benchmark.py`. | `tests/test_t1_evaluate.py` | Đã merge |

### Kết quả kiểm thử
* Chạy `python -m py_compile` và `python -m ruff check` trên toàn bộ file mới/chạm tới: **0 lỗi**.
* Chạy toàn bộ bộ unit test (`python -m unittest discover -s tests -v`): **99 tests chạy — 96 PASS, 3 skipped** (3 ca skipped là smoke test sẵn có ở `test_finetune_b1.py`, `test_infer_b1.py`, `test_infer_b1_runner.py` yêu cầu biến môi trường `B1_FINETUNE_SMOKE=1` / `B1_TEST_ROI`; toàn bộ test T1-1 → T1-6 và B0/B1 unit test không phụ thuộc dữ liệu ngoài đều **PASS 100%** trong môi trường CI chỉ có `numpy`, `pandas`, `PyYAML`, `torch` CPU).
* Kiểm chứng thực tế trên dữ liệu Phương án A (chạy vào thư mục tạm ngoài repo, không làm bẩn git tree):
  * `inspect_data.py --dataset vicocktail`: quét `28,756` mẫu (`27,589` train / `408` nhóm nguồn / `38.322h`, `1,167` test / `20` nhóm nguồn / `1.857h`), `0` lỗi; `--dataset grid`: `2,000` mẫu (`s1`, `s2` / `1.667h`), `0` lỗi.
  * `build_manifest.py --dataset vicocktail --hours 1 5 10 30`: sinh `overfit_16.tsv` (`16` mẫu), `train_1h.tsv` (`839` mẫu), `train_5h.tsv` (`3,682` mẫu), `train_10h.tsv` (`7,160` mẫu), `train_30h.tsv` (`21,060` mẫu), `val.tsv` (`1,341` mẫu / `26` speakers), `test.tsv` (`1,167` mẫu / `20` speakers), lồng nhau nghiêm ngặt và 0% giao speaker.
  * `extract_roi.py` trích ROI `(T, 96, 96)` `uint8` @ `25.0 FPS` + Visual QA trên `overfit_16` của ViCocktail (`16/16` clips, `1,293` frames, `mean_missing_face_ratio=0.0`) và GRID (`s1`, `s2`, `mean_missing_face_ratio=0.0`), kiểm tra nạp thẳng qua `VSRDataset` và `finetune_b1._read_manifest()` thành công.

### Lưu ý kỹ thuật cho Tech Leader & Đồng đội khi ghép nối
1. **Đường dẫn tương đối POSIX:** Mọi `video_path` và `roi_path` ghi trong `.tsv` đều là đường dẫn tương đối POSIX tính từ gốc repo (ví dụ `data/raw/vicocktail/data/avvn-train-000000.tar::0000000000.video` và `data/processed/roi/vicocktail/train/<speaker_id>/<clip_id>.npy`), không chứa `C:\` hay `D:\` kể cả khi dữ liệu thô đặt ở ổ đĩa khác qua `--raw-root`.
2. **Tương thích trực tiếp với B0 & B1:** `build_manifest.py` sinh đúng 8 cột và `extract_roi.py --update-manifest-frames` đồng bộ `num_frames` khớp `roi.shape[0]` để `VSRDataset` (TV2) và `finetune_b1.py` / `infer_b1.py` (TV3) đọc trực tiếp.
3. **Khóa Modality & Tiếng Việt:** Toàn bộ pipeline khóa cứng `strip_audio=True` và `input_modality="visual_only"`, chuẩn hóa `transcript` 1 dòng Unicode `NFC`, bảo toàn 100% dấu/thanh điệu.

---

## 2. Hướng dẫn tạo & giải nén gói ROI `.npy` cho Thành viên 2 và Thành viên 3

Vì `/data/raw/`, `/data/processed/` và `/runs/` được cấu hình trong `.gitignore`, Thành viên 1 sinh bộ manifest + ROI `.npy` cục bộ rồi đóng gói chia sẻ cho TV2 (`B0`) và TV3 (`B1`):

```powershell
# 1. (TV1) Kiểm kê dữ liệu thô & sinh bộ manifest chuẩn (trỏ --raw-dir nếu lưu ở ổ đĩa khác;
# thêm --preserve-test-tsv để tuyệt đối không ghi đè data/manifests/test.tsv đã đóng băng)
python scripts/inspect_data.py --dataset vicocktail --raw-dir D:\LEARNING\THESIS\vsr-vn\data\raw\vicocktail --out-csv data/manifests/error_list.csv
python scripts/build_manifest.py --dataset vicocktail --raw-dir D:\LEARNING\THESIS\vsr-vn\data\raw\vicocktail --out-dir data/manifests --hours 1 5 10 30 --seed 42 --preserve-test-tsv

# 2. (TV1) Sinh vocab.json từ tập train đầy đủ (dùng chung cho B0-G / B0-L, vocab_size=94)
python -m src.data.tokenizer --manifest data/manifests/train_30h.tsv --out data/manifests/vocab.json --split train

# 3. (TV1) Trích xuất gói ROI .npy (ví dụ overfit_16, 1h, 5h, val, test) + đồng bộ num_frames + Visual QA
python scripts/extract_roi.py `
  --manifests data/manifests/overfit_16.tsv data/manifests/train_1h.tsv data/manifests/train_5h.tsv data/manifests/val.tsv data/manifests/test.tsv `
  --raw-root D:\LEARNING\THESIS\vsr-vn\data\raw `
  --precropped-lip-roi `
  --skip-existing `
  --update-manifest-frames `
  --qa-samples 36 `
  --qa-out data/processed/roi/qa_vicocktail

# 4. (TV1) Đóng gói thư mục manifest + ROI đã trích thành file nén chia sẻ (giữ nguyên cấu trúc từ gốc repo)
tar -cf vsr_vn_roi_bundle_5h.tar data/manifests data/processed/roi
```

**Trên máy của Thành viên 2 (train B0) và Thành viên 3 (fine-tune / infer B1):** giải nén gói ngay tại thư mục gốc repo `vsr-vn` để giữ nguyên cấu trúc tương đối `data/manifests/*.tsv` và `data/processed/roi/<dataset>/<split>/<speaker_id>/<clip_id>.npy`:

```powershell
# Giải nén tại thư mục gốc repository (Windows/Linux đều hỗ trợ lệnh tar)
tar -xf vsr_vn_roi_bundle_5h.tar

# Kiểm tra nhanh sự khớp giữa manifest và file .npy trước khi train B0 / B1
python scripts/extract_roi.py --manifests data/manifests/overfit_16.tsv data/manifests/val.tsv data/manifests/test.tsv --qa-only --qa-samples 16 --qa-out runs/_qa_check
```

---

## 3. Các task giai đoạn sau & phụ thuộc

| Mã | Giai đoạn | Công việc | Phụ thuộc cần chờ từ đồng đội |
| :--- | :--- | :--- | :--- |
| **T1-7** | Giai đoạn sau (Mốc 3 — `P2`) | `src/preprocess/preprocess_p2.py`: cải tiến tiền xử lý độc lập (xuất sang `data/processed/roi_p2/`) bật/tắt qua YAML config để đối chứng công bằng có/không có `P2`. | Cần kết quả baseline `B0` (`B0-G`/`B0-L` của TV2), `B1` (`T3-4`/`T3-5` của TV3) và cấu hình `P0`/`P1` chốt trước khi chọn cấu hình đối chứng `P2`. |

---

## 4. Lệnh kiểm tra nhanh cho reviewer

```bash
# 1. Chạy toàn bộ bộ unit test (tương thích CI không cần cv2 / huggingface_hub / mediapipe / dữ liệu thật)
python -m unittest discover -s tests -v

# 2. Kiểm tra lint & compile các module T1
python -m py_compile src/data/sources.py scripts/prepare_option_a_data.py scripts/inspect_data.py scripts/build_manifest.py src/preprocess/__init__.py src/preprocess/mouth_roi.py scripts/extract_roi.py
python -m ruff check src/data/sources.py scripts/prepare_option_a_data.py scripts/inspect_data.py scripts/build_manifest.py src/preprocess/__init__.py src/preprocess/mouth_roi.py scripts/extract_roi.py tests/test_t1_inspect_manifest.py tests/test_t1_preprocess.py

# 3. Xem trước kế hoạch tải Phương án A không tải dữ liệu nặng (cần huggingface_hub)
python scripts/prepare_option_a_data.py download-vicocktail --dry-run
```
