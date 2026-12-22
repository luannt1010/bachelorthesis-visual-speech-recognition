# VSR-VN Manifests & Preprocessed Lip ROI (ViCocktail — Option A)

Thư mục này chứa bộ manifest 8 cột đã đóng băng (UTF-8, chuẩn Unicode `NFC` bảo toàn 100% dấu thanh điệu tiếng Việt, 0% rò rỉ `speaker_id` giữa `train`/`val`/`test`), `vocab.json` và `error_list.csv`.

## 1. Tải gói Lip ROI `.npy` đã tiền xử lý

Do `/data/processed/` không lưu trên Git, toàn bộ tệp ROI (`grayscale uint8`, shape `(T, 96, 96)`, `25.0 FPS`, `visual_only`) được lưu tại thư mục Google Drive chung của nhóm:

- **Google Drive:** [VSR-VN Preprocessed ROI Folder](https://drive.google.com/drive/folders/1U9yFvEDYPam7hLFzgje5AWYjKNzmP9ob?usp=drive_link)

| Tệp nén | Nội dung | Dung lượng | Phục vụ mốc |
| :--- | :--- | :--- | :--- |
| `roi_vicocktail_val_test.tar.gz` | Toàn bộ `val` (1.341 clip) và `test` (1.167 clip) | ~1.94 GiB | Đánh giá B0, B1, C1, C2 |
| `roi_vicocktail_train_5h.tar.gz` | Toàn bộ `train_5h` (3.682 clip, đã bao gồm `overfit_16` và `train_1h`) | ~2.40 GiB | Mốc 1 (`overfit_16`, `1h`) & Mốc 2 (`5h`) |

> **Lưu ý về bản lọc Gate 1:** 2 gói `.tar.gz` trên Google Drive là bản đầy đủ **trước khi lọc** (`1.341` tệp `.npy` cho `val` + `1.167` tệp `.npy` cho `test`, và `3.682` tệp `.npy` cho `train_5h`). Các tệp manifest sau lọc Gate 1 (`[0.6s, 8.0s]` và lọc transcript tiếng Việt sạch) tham chiếu `1.071` clip `val` và `2.989` clip `train_5h` sạch (cùng `720` clip `train_1h`, `16` clip `overfit_16` và giữ nguyên `1.167` clip `test.tsv`) — đây là **tập con 100%** của các gói trên Drive, nên **không cần tải lại** gói ROI `.tar.gz`.

## 2. Cách giải nén vào đúng đường dẫn `roi_path`

Đặt các tệp `.tar.gz` tại **thư mục gốc repo** rồi chạy (dùng được trên cả Windows PowerShell và Linux/macOS bash):

~~~bash
tar -xzf roi_vicocktail_val_test.tar.gz
tar -xzf roi_vicocktail_train_5h.tar.gz
~~~

Sau khi giải nén, cấu trúc thư mục sẽ khớp trực tiếp cột `roi_path` trong các tệp `.tsv`:

~~~text
data/processed/roi/vicocktail/
├── train/<speaker_id>/<clip_id>.npy
├── val/<speaker_id>/<clip_id>.npy
└── test/<speaker_id>/<clip_id>.npy
~~~

## 3. Lệnh chạy kiểm thử nhanh

- **B0 (`overfit_16` / `train_1h`):** `python scripts/train_b0.py --config configs/b0_gru.yaml`
- **B1 (`train_5h`):** `python scripts/finetune_b1.py --config configs/b1_finetune.yaml`
- **Tự trích xuất bổ sung (cho `train_10h` / `train_30h`):** xem hướng dẫn trong `docs/REPORT_T1_P1.md`.