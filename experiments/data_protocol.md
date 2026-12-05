# Biên Bản Điều Chỉnh Giao Thức Dữ Liệu Dự Án VSR-VN (Phương Án A)

- **Ngày lập:** `2026-12-03`
- **Người trình:** Nhóm thực hiện đề tài VSR-VN
- **Người xác nhận:** ThS. Vũ Hà Anh (Giảng viên hướng dẫn)
- **Trạng thái:** Đã chuyển đổi sang **Phương án A (ViCocktail Chính + GRID Sanity/EN Check)** và đóng băng bộ manifest thực nghiệm
- **Tài liệu căn cứ:** [voxmm_feasibility_report.md](voxmm_feasibility_report.md), [voxmm_audit_summary.json](voxmm_audit_summary.json), [manifest_summary.json](../data/manifests/manifest_summary.json)

---

## (a) Rào cản bản quyền và quyền truy cập LRS3 / LRS2

Theo đề cương ban đầu, nhánh tiếng Anh của VSR-VN dự kiến đối chuẩn trên hai tập dữ liệu chuẩn mực là **LRS3** (TED/TEDx) và dự phòng **LRS2** (BBC). Tuy nhiên, trong quá trình tiếp cận dữ liệu thực tế:
- **LRS3** và **LRS2** hiện bị giới hạn phân phối / đóng cổng tải tự do công khai do các ràng buộc bản quyền và thỏa thuận cấp phép (Oxford/BBC/TED), không thể hoàn tất thủ tục cấp quyền và tải dữ liệu trong khung thời gian thực hiện đồ án.
- Vì vậy, nhóm buộc phải khảo sát các nguồn dữ liệu mở thay thế (trong đó có **VoxMM**) hoặc chuyển hướng sang bộ dữ liệu mở tiếng Việt có sẵn quyền truy cập hợp pháp là **ViCocktail** kết hợp bộ **GRID** công khai.

---

## (b) Tóm tắt số liệu định lượng loại bỏ VoxMM

Nhóm đã thực hiện kiểm định tự động (chi tiết trong [voxmm_feasibility_report.md](voxmm_feasibility_report.md) và [voxmm_audit_summary.json](voxmm_audit_summary.json)) quét 100% nguồn dữ liệu VoxMM (289 tệp JSON metadata, phân tập `train.txt`/`test.txt`, `vmm_facetrack.zip`, `vmm_interjection_list.txt` và kiểm tra tính khả thi tải YouTube hai tầng `oEmbed` + `yt-dlp` phiên bản `2026.11.23`):

| Hạng mục kiểm định | Kết quả định lượng thực tế | Đánh giá so với yêu cầu VSR-VN |
|---|---|---|
| Nội dung `vmm_facetrack.zip` | 289 tệp JSON tọa độ (`1,123.52 MB` giải nén), **0 tệp video/ảnh** | Bắt buộc tự tải toàn bộ video gốc từ YouTube |
| Phễu lọc segment sạch (từ 111,015 đoạn) | Loại `61,496` off-screen, `4,026` overlap, `1,103` rỗng/thán từ -> còn **44,390 đoạn (39.99%)** | Miền hội thoại nhiều người, phần lớn bị cắt cảnh/khuất mặt |
| Rò rỉ speaker (`train` vs `test`) | `train`: 751 speaker sạch; `test`: 125 speaker sạch; trùng = **0** | Không trùng speaker, nhưng **thiếu tập `val` tách riêng** |
| Mất liên kết YouTube (`oEmbed` 289 video) | `255` sống, `20` lỗi 404, `14` hạn chế 401/403 (**11.76% mất**) | Độ hao hụt nguồn YouTube thực tế cao |
| Kiểm chứng tải `yt-dlp` (mẫu phân tầng 30 video, `player_client=android`, `delay=1.5s`) | `26/30` khả dụng (**86.67%**), `4/30` hỏng (`2 private`, `1 deleted`, `1 unavailable`) -> **mất 13.33%** (riêng `train`: 84.0%) | Không thể khôi phục toàn bộ tập gốc |
| Thời lượng `train` sạch khả dụng thực tế | **28.67 giờ** (tính theo mặt hiển thị `face_track`: **26.86 giờ**); tập `test`: 2.53h (`2.41h` facetrack) | **KHÔNG đạt ngưỡng >= 30.0 giờ** (và chưa trừ thêm tập `val`) |
| Rủi ro chất lượng Lip ROI (YouTube SABR) | **100.0% (`26/26`) video bị ép độ phân giải tối đa `<= 360p`**, **0.0% đạt `>= 720p`** | **Rủi ro CAO**: mờ vùng miệng (`88x88`), sai lệch landmarks |

**Kết luận kiểm định:** VoxMM nhận phán quyết **`KHÔNG KHẢ THI`** để làm bộ dữ liệu đối chuẩn chính cho VSR-VN.

---

## (c) Thiết kế Phương án A (Option A) & Số liệu Manifest đã đóng băng

Để giữ vững tính khoa học, tiến độ thực nghiệm và khả năng tái lập hoàn toàn bằng dữ liệu mở hợp pháp, dự án chuyển sang **Phương án A**:

1. **ViCocktail làm bộ dữ liệu đối chuẩn chính (10h / 30h)**:
   - Khai thác nguồn mở công khai `nguyenvulebinh/ViCocktail` trên Hugging Face (~271 giờ tổng theo bài báo: 269h train và ~2h test / 36 người nói).
   - **Tải chọn lọc tiết kiệm băng thông & ổ đĩa** (qua [prepare_option_a_data.py](../scripts/prepare_option_a_data.py)): Tải trọn bộ tập test sạch `data/avvn-test-000000.tar` (bỏ qua toàn bộ 8 shard nhiễu âm thanh `data/avvn-test_snr_*_interferer_*.tar` tiết kiệm ~5.6 GB) và chỉ tải 14 shard `train` đầu tiên (`avvn-train-000000.tar` .. `avvn-train-000013.tar`, ~14.2 GB) thay vì toàn bộ 99 shard.
   - **Thông số kỹ thuật đã xác minh thực tế**:
     - Định dạng WebDataset `.tar` gồm 4 tệp thành phần cho mỗi mẫu: `.sample_id`, `.length`, `.label`, `.video`.
     - Luồng `.video` là MP4 H.264, độ phân giải **`96x96` đã cắt sẵn vùng miệng (`precropped_lip_roi: true`, `skip_face_detection: true`)**, tốc độ **`25.00 FPS`**, trích xuất ra `.npy` grayscale `uint8` shape `(T, 96, 96)`.
     - Container MP4 có kèm track âm thanh 84 kbps, nhưng pipeline bắt buộc bỏ qua / loại bỏ hoàn toàn âm thanh khi nạp mô hình (**`strip_audio: true`**, **`input_modality: visual_only`**).
     - **Chuẩn hóa văn bản**: 100% `transcript` (8 cột sinh bởi [build_manifest.py](../scripts/build_manifest.py)) ở chuẩn **Unicode NFC**, bảo toàn tuyệt đối toàn bộ dấu phụ và thanh điệu tiếng Việt.
   - **Ghi chú minh bạch về phân tách nhóm nguồn**: Bài báo ViCocktail công bố tập test ~2 giờ / 36 người nói; trên kho WebDataset công khai `avvn-test-000000.tar`, khi định danh tách chống rò rỉ theo mã video nguồn (`sample_id.rsplit("_", 4)[0]`), hệ thống ghi nhận **20 nhóm video nguồn độc lập** (`1,167` mẫu, `1.8898` giờ theo số frame giải mã thực tế @ `25.00 FPS`). Toàn bộ các tệp TSV đã đóng băng đạt **0% giao nhau về `speaker_id`** giữa `train`, `val` và `test`.
   - **Bảng thống kê 7 phân tập ViCocktail đã đồng bộ** (tại `data/manifests/`, đối chiếu từ [manifest_summary.json](../data/manifests/manifest_summary.json)):

| Phân tập TSV | Số mẫu | Số nhóm nguồn (`speaker_id`) | Tổng số khung hình (`total_frames`) | Thời lượng (giờ) | Thời lượng (giây) | Ghi chú kiểm định |
|---|---:|---:|---:|---:|---:|---|
| [overfit_16.tsv](../data/manifests/overfit_16.tsv) | 16 | 16 | 1,293 | 0.0144 | 51.72 | Tập kiểm thử overfit (`overfit_16 ⊂ train_1h`) |
| [train_1h.tsv](../data/manifests/train_1h.tsv) | 839 | 382 | 90,517 | 1.0057 | 3,620.68 | Tập con pilot (`train_1h ⊂ train_5h`) |
| [train_5h.tsv](../data/manifests/train_5h.tsv) | 3,682 | 382 | 452,350 | 5.0261 | 18,094.00 | Tập benchmark 5h (`train_5h ⊂ train_10h`) |
| [train_10h.tsv](../data/manifests/train_10h.tsv) | 7,160 | 382 | 902,320 | 10.0258 | 36,092.80 | Tập mở rộng 10h (`train_10h ⊂ train_30h`) |
| [train_30h.tsv](../data/manifests/train_30h.tsv) | 21,060 | 382 | 2,702,310 | 30.0257 | 108,092.40 | Ngân sách huấn luyện chuẩn 30h |
| [val.tsv](../data/manifests/val.tsv) | 1,341 | 26 | 185,014 | 2.0557 | 7,400.56 | Tách độc lập nhóm nguồn khỏi `train` & `test` |
| [test.tsv](../data/manifests/test.tsv) | 1,167 | 20 | 170,078 | 1.8898 | 6,803.12 | Tập test sạch `avvn-test-000000.tar` (bất biến) |

2. **GRID làm bộ kiểm thử pipeline (Sanity Check) & đối chứng tiếng Anh tách người nói**:
   - Tải mẫu công khai từ **GRID** (bước đầu với 2 người nói `s1`, `s2`, mở rộng tách speaker khi cần đối chứng tiếng Anh).
   - Khác với ViCocktail (`precropped_lip_roi: true`), bộ **GRID** và **Web Dashboard MVP** giữ **`precropped_lip_roi: false`**, **`skip_face_detection: false`**, bắt buộc chạy đầy đủ bước dò khuôn mặt, căn chỉnh landmarks và cắt vùng miệng **`96x96`** @ `25.00 FPS` (`strip_audio: true`, `input_modality: visual_only`).
   - Vai trò: kiểm thử nhanh pipeline ROI, chạy kiểm tra overfit lô nhỏ cho **B0** (16–32 mẫu) và cung cấp tham chiếu tiếng Anh kiểm soát, tuyệt đối không đánh đồng WER trên GRID (từ vựng phòng lab 51 từ) với lời nói tự nhiên.

---

## (d) Cam kết bảo toàn mục tiêu đồ án

Việc chuyển sang Phương án A **không làm thay đổi** các đóng góp cốt lõi trong đề cương VSR-VN:
1. **Bảo toàn đầy đủ ma trận so sánh mô hình (`B0`, `B1`, `C1`, `C2`)**:
   - So sánh công bằng trên cùng bộ tiền xử lý Lip ROI, cùng tập chia `overfit_16` / `1h` / `5h` / `10h` / `30h` / `val` / `test`, tuân thủ tuyệt đối hợp đồng tensor mô-đun (`docs/TASK_P1.md`, `src/models/vsr_seq2seq.py`: `[B, C, T, H, W] -> [B, T, D_v] -> [B, T, D_e] -> [B, L, V]`):
     - **B0**: 3D-CNN/ResNet-18 + BiGRU + Attention Seq2Seq.
     - **B1**: Pretrained AV-HuBERT (`ssl_pretrained` cho fine-tuning low-resource; tách biệt hoàn toàn với mốc fine-tuned sẵn).
     - **C1**: Single-factor temporal upgrade (`BiGRU -> Conformer`).
     - **C2**: Single-factor visual front-end upgrade (`Pretrained Video ViT`, tuyệt đối không train Video ViT từ đầu).
2. **Bảo toàn dấu tiếng Việt & minh bạch Modality**:
   - Toàn bộ văn bản tiếng Việt chuẩn hóa **Unicode NFC**, **tuyệt đối không xóa dấu phụ hay thanh điệu**.
   - Quy ước **WER cấp âm tiết phân tách bởi khoảng trắng (`whitespace_syllable`)** và **CER có dấu**, kèm phân tích lỗi ký tự gốc so với lỗi dấu/thanh điệu.
   - Mọi thí nghiệm ghi đầy đủ `pretraining_modality`, `finetuning_input_modality`, `inference_input_modality` (`visual_only`) vào cấu hình và kết quả chạy (`config.yaml`, `eval_report.json`).
3. **Web Dashboard MVP**:
   - Giữ nguyên toàn bộ tính năng upload clip đơn người nói, hiển thị trực quan vùng Lip ROI đã cắt, chạy suy luận so sánh song song các cấu hình mô hình và tính `WER`/`CER` theo thời gian thực khi có câu tham chiếu.

---

## English Summary (For Supervisor Review)

- **Context**: Both **LRS3** and **LRS2** are currently access-restricted due to licensing constraints. A rigorous two-tier quantitative audit of **VoxMM** (`experiments/voxmm_feasibility_report.md`) confirmed it is **NOT FEASIBLE** as the primary benchmark: `vmm_facetrack.zip` contains coordinates only (requiring YouTube downloads), `13.33%` of sampled YouTube links fail (`yt-dlp` `android` client), leaving only **28.67h** of clean segment duration (**26.86h** visible face-track) — below the **30.0h** threshold before even reserving a speaker-disjoint validation split — while **100%** of available videos are capped at **<= 360p** due to YouTube SABR, introducing high Lip ROI degradation risk.
- **Adopted Option A**: VSR-VN transitions its primary **10h / 30h** controlled benchmark to the open Vietnamese **ViCocktail** dataset (`nguyenvulebinh/ViCocktail`, WebDataset `.tar` shards with `.sample_id`, `.length`, `.label`, `.video` containing **pre-cropped 96x96 H.264 Lip ROI @ 25.00 FPS**, `precropped_lip_roi: true`, `skip_face_detection: true`, `strip_audio: true` ignoring the 84 kbps MP4 audio track, `input_modality: visual_only`). From the first 14 `train` shards (`avvn-train-000000..000013.tar`) and the clean `test` shard (`avvn-test-000000.tar`, skipping the 8 noisy `test_snr_*` shards), we froze 7 strictly source-disjoint (`sample_id.rsplit("_", 4)[0]`, 0% `speaker_id` overlap) and 100% Unicode **NFC** manifests under `data/manifests/` (summary in `data/manifests/manifest_summary.json`): `overfit_16.tsv` (**16** samples / **16** groups / **1,293** frames / **0.0144h**), `train_1h.tsv` (**839** samples / **382** groups / **90,517** frames / **1.0057h**), `train_5h.tsv` (**3,682** samples / **382** groups / **452,350** frames / **5.0261h**), `train_10h.tsv` (**7,160** samples / **382** groups / **902,320** frames / **10.0258h**, strict subset of `train_30h`), `train_30h.tsv` (**21,060** samples / **382** groups / **2,702,310** frames / **30.0257h**), `val.tsv` (**1,341** samples / **26** groups / **185,014** frames / **2.0557h**), and `test.tsv` (**1,167** samples / **20** source video groups / **170,078** frames / **1.8898h**, corresponding to the ~2h / 36-speaker test split reported in the ViCocktail paper). Meanwhile, public **GRID** (`precropped_lip_roi: false`) and the **Web Dashboard MVP** retain full face detection, landmark alignment, and 96x96 Lip ROI cropping for raw video sanity checks, B0 overfit verification, and English reference baselines.
- **Preserved Commitments**: The single-factor model comparison matrix (**B0**, **B1**, **C1**, **C2**), strict `visual_only` modality logging, **NFC** diacritic-preserving Vietnamese evaluation (`whitespace_syllable` WER + CER), and the interactive **Web Dashboard MVP** remain 100% intact.
