# Hướng Dẫn Thu Thập & Xử Lý Data Nguồn 2 (TV2 — Chỉ Tiêu ≥ 4h Sạch)

## 1. Điều kiện tiên quyết
- Cài đầy đủ các gói Python trong `.venv`:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install yt-dlp yt-dlp-ejs faster-whisper opencv-python mediapipe
  ```
  > **Lưu ý về `mediapipe`:** `src/preprocess/mouth_roi.py` hỗ trợ cả `mediapipe<0.10.30` (`mp.solutions.face_mesh`) lẫn `mediapipe>=0.10.30` / `1.x` (`mp.tasks.vision.FaceLandmarker`, phù hợp Python 3.14+). Lần chạy đầu với bản `1.x` sẽ tự tải model `face_landmarker.task` (~3.7 MB) về `~/.cache/vsr_vn/`. Có thể đặt biến môi trường `VSR_FACE_LANDMARKER_MODEL` để trỏ tới file model offline.
- **Bắt buộc cài thêm `ffmpeg`** để `yt-dlp` tải và ghép video YouTube ≥ 720p (nếu thiếu `ffmpeg`, script sẽ tự fallback sang luồng progressive có thể thấp hơn 720p và dùng `cv2` để cắt clip):
  ```powershell
  winget install Gyan.FFmpeg
  ```
  *(Cài xong mở lại terminal để nhận lệnh `ffmpeg`.)*

---

## 2. Điền danh sách nguồn video (`sources_tv2.csv`)
Mở file `data/raw/source2/sources_tv2.csv` và thêm từng dòng theo dạng:
```csv
url_or_path,speaker_id,note
https://www.youtube.com/watch?v=...,s2_tv2_vtv_btv01,Bản tin VTV cận mặt
https://www.youtube.com/watch?v=...,s2_tv2_tedx_01,TEDx VN diễn giả A
D:\Videos\bai_giang_01.mp4,s2_tv2_lec_01,Bài giảng ĐH
```

**Lưu ý chọn nguồn để tỷ lệ giữ lại cao (đạt 4h sạch từ ~10–15h thô):**
- Ưu tiên video **1 người nói chính diện (`yaw < 15°`), độ phân giải ≥ 720p**, mặt rõ, không đeo khẩu trang/che miệng.
- Tránh talkshow nhiều người nói đè, video nhiều B-roll/slide toàn màn hình (dễ bị loại do `missing_face_ratio >= 0.05`).
- Mỗi người nói khác nhau đặt một `speaker_id` riêng (tiền tố `s2_tv2_...` để không trùng với TV1/TV3).
- Nhớ trao đổi danh sách kênh/video với TV1 và TV3 để **không tải trùng**.

---

## 3. Chạy pipeline tự động (v2)
```powershell
.\.venv\Scripts\python.exe scripts/prepare_source2.py --sources data/raw/source2/sources_tv2.csv --export-audio-qa 25
```

Script (phiên bản v2) sẽ tự động:
1. Tải video `≥ 720p` vào `data/raw/source2/videos/`.
2. Chạy `faster-whisper` (`large-v3`, `beam_size=5`, `--batch-size 8`, `temperature=0.0`, `vad_filter=True`, `word_timestamps=True`) trên RTX 3060 để lưu raw word cache (`*_raw_words.json`) và lấy **mốc cắt thực theo từng từ** (tránh lỗi làm tròn giây).
3. Tách cụm ngắn (`--target-chunk-sec 3.0`, khoảng nghỉ `>= 0.25s`, dấu câu khi cụm `>= 0.9s`, và tự tách quanh từ tiếng Anh/ngoại lai để giữ lại các cụm tiếng Việt sạch bên cạnh), sau đó lọc độ tin cậy (`avg_logprob >= -0.4`, `no_speech_prob <= 0.4`), tốc độ nói (`1.5 – 6.5 từ/giây`), xóa dấu câu bằng `normalize_text(..., strip_punctuation=True)`, và lọc âm vị tiếng Việt thuần `NFC` dùng `scripts.build_manifest.is_clean_vietnamese_transcript`.
4. Cắt từng clip ngắn độc lập (`25 FPS`) vào `data/raw/source2/clips/<speaker_id>/`, quét đổi cảnh (`scene_cut` trên toàn bộ frame thu nhỏ `160×90`) và quét đơn người chính diện bằng Haar cascade.
5. Trích ROI `(T, 96, 96)` `.npy` vào `data/processed/roi/source2/train/<speaker_id>/` (mặc định khóa `--detector mediapipe`), loại bỏ clip có:
   - mất mặt ở biên đầu/cuối (`edge_missing_face`) hoặc `missing_face_ratio >= 0.05`,
   - khung hình phẳng/rác (`min_frame_std < 12.0`),
   - nhảy/trượt hộp miệng hoặc nhảy ROI đột biến (`roi_jump_or_slip`),
   - miệng khép/bất động suốt đoạn nói dựa trên **MAR** (`mar_std < 0.022` hoặc `mar_p95_p05 < 0.06`).
6. Xuất manifest 8 cột chuẩn tại `data/manifests/source2_tv2.tsv` và thống kê tại `data/manifests/source2_tv2_summary.json` (kèm `multiple_of_25_frames_ratio`, `mean_duration_sec`, `mean_wps`).
7. *(Tùy chọn)* Với `--export-audio-qa N`, cắt thêm `N` clip mẫu **có giữ âm thanh** vào `data/processed/roi/source2/audio_qa/` kèm `audio_qa_manifest.tsv` để nghe kiểm chứng trước khi bàn giao (**không đưa vào tập train/ROI**).

> **Lưu ý về `speaker_id` (chỉ dùng cho `train`):** Các video podcast/phỏng vấn thường có 1 host + 1 guest; nhóm video trùng host có thể dùng chung 1 `speaker_id` theo quy ước thu thập. Vì một `speaker_id` có thể chứa cả host lẫn guest, **toàn bộ Nguồn 2 chỉ đưa vào `train`**, tuyệt đối không dùng để chia `val`/`test` theo `speaker_id`.

---

## 4. Kiểm tra & Bàn giao cho TV1
- Kiểm tra `data/manifests/source2_tv2_summary.json`: đảm bảo `"target_hours_met": true` (`total_hours >= 4.0`) và `multiple_of_25_frames_ratio` thấp (~4–5%, không còn cụm tròn giây).
- Nghe thử các clip mẫu trong `data/processed/roi/source2/audio_qa/` để xác nhận mốc cắt khớp tiếng và transcript sạch.
- Chạy Visual QA và kiểm tra tính nhất quán manifest + `.npy` trước khi bàn giao:
  ```powershell
  .\.venv\Scripts\python.exe scripts/extract_roi.py --manifests data/manifests/source2_tv2.tsv --qa-only --qa-out data/processed/roi/source2/qa
  .\.venv\Scripts\python.exe scripts/extract_roi.py --manifests data/manifests/source2_tv2.tsv --check-consistency
  ```
- Bàn giao cho TV1:
  - File `data/manifests/source2_tv2.tsv`
  - Thư mục clip cắt `data/raw/source2/clips/` (và/hoặc thư mục ROI `data/processed/roi/source2/train/`).
