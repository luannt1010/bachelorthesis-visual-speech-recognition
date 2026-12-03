# Báo Cáo Kiểm Định Tính Khả Thi VoxMM cho Dự Án VSR-VN

- **Thời điểm kiểm định (UTC):** `2026-11-28T16:28:02.628350+00:00`
- **Kết luận cuối cùng:** **`KHÔNG KHẢ THI — CHUYỂN NGAY SANG LRS3 / LRS2`**

## 1. Kiểm tra các nguồn dữ liệu còn lại (Module A)
- **`vmm_interjection_list.txt`:** 50 dòng (57 mục chuẩn hóa duy nhất). Ví dụ: `['uhh', 'yeah', 'oh', 'mhm', 'aha', 'umm', 'ahh', 'wow', 'boom', 'whoa']`
- **`DATA_FACETRACK_URL`:** HTTP `200`, dung lượng `không rõ (server không trả Content-Length)`, Content-Type `text/html; charset=utf-8` (method: `GET Range 0-1023`).
- **`DATA_WAV_URL`:** HTTP `200`, dung lượng `không rõ (server không trả Content-Length)`, Content-Type `text/html; charset=utf-8` (method: `GET Range 0-1023`).
  > **Quy tắc minh bạch modality VSR-VN:** vmm_wav.zip là dữ liệu âm thanh (audio). Theo quy tắc minh bạch modality của VSR-VN, TUYỆT ĐỐI KHÔNG dùng làm đầu vào cho suy luận `visual_only`.
- **Kiểm tra `vmm_facetrack.zip`:** `289` tệp, giải nén ~`1123.52 MB`, đuôi tệp `{'.json': 289}`.
  - **Kết luận nội dung:** vmm_facetrack.zip CHỈ CHỨA TỌA ĐỘ KHUNG MẶT / METADATA (JSON/CSV/PKL), KHÔNG chứa video hay ảnh cắt sẵn -> BẮT BUỘC phải tự tải video YouTube.
  - Mẫu `1` (`face_track/MF2e2NeT-wA.json`): `{ | 	"version": "1.0.0", | 	"frame_size": [ | 		1280, | 		720 | 	], | 	"FPS": 25, | 	"face_tracks": [ | 		{ | 			"track_index": 0, | 			"confidence": 1.941303, | 			"frame": [ | 				106, | 				107, | 				108, | 				109, | 				110, | 	`
  - Mẫu `2` (`face_track/bjZKHyUcAjM.json`): `{ | 	"version": "1.0.0", | 	"frame_size": [ | 		1280, | 		720 | 	], | 	"FPS": 25, | 	"face_tracks": [ | 		{ | 			"track_index": 0, | 			"confidence": 3.694562, | 			"frame": [ | 				0, | 				1, | 				2, | 				3, | 				4, | 				5,`

## 2. Phân tích toàn bộ 289 JSON metadata & split (Module B)

| Split | Videos | Video Dur (h) | Utterance (h) | On-screen (h) | Overlapped (h) | Clean Segs | Clean Seg Dur (h) | Clean FaceTrack (h) | Unique Spk (Clean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 247 | 101.57 | 80.35 | 36.76 | 1.10 | 40977 | 34.13 | 31.97 | 751 |
| `test` | 42 | 7.70 | 6.26 | 3.19 | 0.26 | 3413 | 2.53 | 2.41 | 125 |
| `unassigned` | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.00 | 0.00 | 0 |
| `all` | 289 | 109.27 | 86.61 | 39.95 | 1.35 | 44390 | 36.66 | 34.38 | 876 |

- **Phễu lọc segment (tổng 111,015 segment):** bị loại do off-screen/không có face_track=`61,496`, bị loại do overlap=`4,026`, bị loại do rỗng/chỉ thán từ=`1,103`, **giữ lại sạch=`44,390`** (39.99%; trong đó `singing=True` là `4`).
- **Speaker leakage (toàn bộ segment):** train=`2227`, test=`367`, trùng=`0` (`0.0%` tập test).
- **Speaker leakage (chỉ segment sạch):** train=`751`, test=`125`, trùng=`0` (`0.0%` tập test).
- **Phân bố độ dài câu sạch:** số từ `p50=7.0`, `mean=9.556`, `p90=20.0`, `max=60.0` | buckets={'2_3_words': 6644, '8_15_words': 14179, '4_7_words': 12571, '1_word': 3277, '16_plus_words': 7719}.
- **Phân bố thời lượng câu sạch (giây):** `p50=2.335s`, `mean=2.973s`, `p90=5.843s`, `max=21.63s` | buckets={'1_2s': 12388, 'lt_1s': 6396, '2_5s': 19084, '5_10s': 5677, 'ge_10s': 845}.

## 3. Kiểm tra tính khả thi liên kết YouTube (Module C)
- **Tier 1 (oEmbed trên 289 video):** `{'unavailable_404': 20, 'available': 255, 'restricted_401_403': 14}` -> tỷ lệ không truy cập được qua oEmbed: `11.76%`.
- **Tier 2 (`yt-dlp` trên 30 video; `player_client=['android']`, `cookies=không`, `sleep_interval_requests=1.5s`):** `{'available': 26, 'private': 2, 'deleted_or_unavailable': 1, 'other_error': 1}` -> khả dụng có luồng hình ảnh `86.67%`, mất/lỗi `13.33%` (`no_video_stream=0`).
  - Độ phân giải tối đa `<=360p` (giới hạn SABR): `26` (`100.0%`) | đạt `>=720p`: `0` (`0.0%`).
  - Chi tiết độ phân giải: `{'le_360p': 26}` | FPS: `{'30.0': 16, '25.0': 5, '24.0': 5}` | Ước lượng dung lượng đĩa tổng: `~14.44 GB`.
- **Tổng thời lượng VSR đơn người nói KHẢ DỤNG THỰC TẾ (Ước lượng theo tỷ lệ tải thực tế yt-dlp (mẫu 30 video; train=84.0%, test=100.0%)):**
  - **`train` sạch khả dụng:** **`28.67 giờ`** (face_track thực hiển thị: `26.86 giờ`)
  - **`test` sạch khả dụng:** **`2.53 giờ`** (face_track thực hiển thị: `2.41 giờ`)

## 4. Đối chiếu trực tiếp với Proposal VSR-VN & Kết luận (Module D)
1. **Đạt >= 30 giờ huấn luyện sạch + val/test tách biệt người nói (speaker-disjoint)?** KHÔNG (train sạch khả dụng = `28.67h` [face_track=`26.86h`] so với mục tiêu `>= 30h` + `val` tách riêng; speaker-disjoint train/test = `CÓ`).
2. **Cần tự tải video YouTube & tỷ lệ mất dữ liệu?** `CÓ` — tỷ lệ mất/lỗi link YouTube ghi nhận `13.33%`.
3. **Mức độ khớp bài toán single-speaker sentence-level VSR & đối chiếu mốc AV-HuBERT (B1) so với LRS3/LRS2?** VoxMM là dữ liệu hội thoại nhiều người nói (nhiều đoạn bị off-screen, cắt cảnh chuyển người nói giữa câu, chứa thẻ `{uhh}`/`(3rd/third)` và nhiễu nền), khác biệt lớn với miền TED-talk đơn người nói chuẩn hóa của **LRS3** (nơi mốc pretrained **AV-HuBERT B1** được huấn luyện và đánh giá chuẩn 10h/30h).
4. **Rủi ro chất lượng Lip ROI (SABR / Độ phân giải) — Mức `CAO`:** Có 100.0% video khả dụng bị giới hạn độ phân giải tối đa <=360p (do SABR), chỉ 0.0% đạt >=720p -> rủi ro cao làm mờ vùng miệng và giảm độ chính xác căn chỉnh facial landmarks khi crop lip ROI (88x88 / 96x96) trên cảnh quay toàn thân/nhiều người. (`<=360p`: `100.0%`, `>=720p`: `0.0%`).
5. **KẾT LUẬN CUỐI CÙNG:** **`KHÔNG KHẢ THI — CHUYỂN NGAY SANG LRS3 / LRS2`**
   - Thời lượng huấn luyện sạch khả dụng (28.67h) KHÔNG đạt ngưỡng tối thiểu 30.0h.
   - Rủi ro chất lượng lip ROI (CAO): 100.0% video bị giới hạn độ phân giải tối đa <=360p.
   - vmm_facetrack.zip chỉ chứa tọa độ/metadata, không có video/ảnh cắt sẵn -> phải tự tải video YouTube.
   - Tỷ lệ segment sạch dùng được cho VSR đơn người nói thấp (44,390/111,015 = 40.0%); phần lớn bị off-screen, cắt cảnh giữa câu hoặc overlap.
