# Hướng Dẫn Thu Thập & Xử Lý Data Nguồn 2 (TV2 — Chỉ Tiêu ≥ 4h Sạch)

## 1. Điều kiện tiên quyết
- Các gói Python trong `.venv` (`yt-dlp`, `faster-whisper`, `opencv-python`, `mediapipe`) đã được cài sẵn.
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

## 3. Chạy pipeline tự động
```powershell
.\.venv\Scripts\python.exe scripts/prepare_source2.py --sources data/raw/source2/sources_tv2.csv
```

Script sẽ tự động:
1. Tải video `≥ 720p` vào `data/raw/source2/videos/`.
2. Chạy `faster-whisper` (`large-v3` + `vad_filter=True`) trên RTX 3060 để tách đoạn `0.6s – 8.0s`, lọc độ tin cậy cao (`avg_logprob >= -0.6`, `no_speech_prob <= 0.4`) và chuẩn hóa tiếng Việt `NFC`.
3. Cắt từng clip ngắn độc lập (`25 FPS`) vào `data/raw/source2/clips/<speaker_id>/`.
4. Trích ROI `(T, 96, 96)` `.npy` vào `data/processed/roi/source2/train/<speaker_id>/`, loại bỏ clip có `missing_face_ratio >= 0.05`.
5. Xuất manifest 8 cột chuẩn tại `data/manifests/source2_tv2.tsv` và thống kê tại `data/manifests/source2_tv2_summary.json`.

---

## 4. Kiểm tra & Bàn giao cho TV1
- Kiểm tra `data/manifests/source2_tv2_summary.json`: đảm bảo `"target_hours_met": true` (`total_hours >= 4.0`).
- Bàn giao cho TV1:
  - File `data/manifests/source2_tv2.tsv`
  - Thư mục clip cắt `data/raw/source2/clips/` (và/hoặc thư mục ROI `data/processed/roi/source2/train/`).
