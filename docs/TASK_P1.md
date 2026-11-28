# Phân chia task code cấu hình mô hình & benchmark VSR

## 1. Chốt cấu trúc dữ liệu để cả 3 thành viên code theo

### 1.1. Cấu trúc thư mục dữ liệu & phân biệt các tập LRS3
```text
data/
├── raw/
│   ├── lrs3/
│   │   ├── pretrain/                      # ~408h (chưa cần tải/xử lý ở giai đoạn đầu)
│   │   │   └── <youtube_id>/              # ví dụ: 0Fi83BHQsMA/
│   │   │       ├── 00001.mp4              # video crop mặt 224x224, 25 FPS
│   │   │       └── 00001.txt              # Text, Conf, WORD START END, FRAME X Y W H
│   │   ├── trainval/                      # ~30h (nguồn chính tách train 1h/5h/10h và val)
│   │   │   └── <youtube_id>/              # ví dụ: 0Fi83BHQsMA/
│   │   │       ├── 50001.mp4
│   │   │       └── 50001.txt              # Text, Conf, FRAME X Y W H
│   │   └── test/                          # ~1h (giữ cố định, speaker độc lập)
│   │       └── <youtube_id>/
│   │           ├── 00001.mp4
│   │           └── 00001.txt
│   └── grid/                              # dùng kiểm tra pipeline hoặc benchmark riêng
│       └── <speaker_id>/
│           ├── <clip_id>.mpg
│           └── <clip_id>.align
├── processed/
│   ├── roi/                               # ROI môi chuẩn: (T, 96, 96) uint8, 25 FPS, grayscale
│   │   └── <dataset>/                     # lrs3 hoặc grid
│   │       └── <split>/                   # train / val / test
│   │           └── <speaker_id>/
│   │               └── <clip_id>.npy
│   └── roi_p2/                            # nhánh lưu riêng khi thử cải tiến preprocess P2
│       └── <dataset>/
│           └── <split>/
│               └── <speaker_id>/
│                   └── <clip_id>.npy
└── manifests/
    ├── error_list.csv                     # danh sách clip hỏng / trùng / thiếu nhãn
    ├── overfit_16.tsv                     # 8–16 clip ngắn để test học được
    ├── train_1h.tsv                       # pilot ~1h
    ├── train_5h.tsv                       # benchmark ~5h (5h ⊂ 10h)
    ├── train_10h.tsv                      # mở rộng ~10h
    ├── val.tsv                            # tách cố định từ trainval, độc lập speaker
    └── test.tsv                           # giữ cố định từ lrs3/test
```

#### Giải thích các folder trong LRS3 gốc
| Folder | Quy mô | Đặc điểm clip | Nội dung file `.txt` | Quan hệ speaker | Cách dùng giai đoạn đầu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pretrain/`** | ~408h (~118.516 clip) | Clip **dài hơn nhiều** (nhiều câu liền nhau, dễ tốn VRAM nếu không cắt nhỏ) | `Text:`, `Conf:`, bảng `WORD START END ASDSCORE` (mốc từng từ) + `FRAME X Y W H` | Có thể trùng speaker với `trainval/` | **Bỏ qua** ở giai đoạn đầu (chưa cần tải/preprocess) |
| **`trainval/`** | ~30h (~31.982 clip) | Clip **ngắn, gọn theo câu** | `Text:`, `Conf:` + bảng `FRAME X Y W H` (không có bảng `WORD START END`) | Có thể trùng speaker với `pretrain/` | **Nguồn chính** tách `val.tsv` và tập con `1h / 5h / 10h` |
| **`test/`** | ~0.8–1h (1.321 clip) | Clip **ngắn, gọn theo câu** | Giống `trainval/` | **Độc lập hoàn toàn** với `pretrain/` & `trainval/` | **Giữ cố định** làm `test.tsv` để benchmark cuối |

- **Định dạng mỗi cặp file LRS3:**
  - `.mp4`: video đã crop quanh khuôn mặt kích thước `224×224`, tốc độ `25 FPS`, kèm audio `16 kHz` (**bỏ audio** khi chạy VSR).
  - `.txt`: chứa transcript viết IN HOA (`Text:`), độ tin cậy căn chỉnh (`Conf:`), và tọa độ khung mặt theo từng frame (`FRAME X Y W H`); riêng `pretrain/` có thêm mốc từng từ (`WORD START END ASDSCORE`).
  - *(Lưu ý: `vmm_*.zip` hiện có không thuộc cấu trúc LRS3 chuẩn, không trộn chung.)*
- **File ROI môi sau preprocess (`data/processed/roi/`):** giữ đúng `25 FPS`, cắt vùng miệng `96×96` grayscale, chuẩn hóa tương thích checkpoint `B1 (AV-HuBERT)`; lúc nạp vào mô hình crop `88×88` (random crop khi train, center crop khi val/test).

### 1.2. Schema Manifest (`.tsv`, phân tách bằng tab)
| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `id` | `str` | Mã duy nhất của clip (ví dụ: `trainval/0Fi83BHQsMA/50001`) |
| `video_path` | `str` | Đường dẫn tương đối tới `.mp4` gốc |
| `roi_path` | `str` | Đường dẫn tương đối tới `.npy` (hoặc `.mp4`) ROI môi |
| `num_frames` | `int` | Số khung hình sau preprocess |
| `duration_sec` | `float` | Thời lượng clip (giây) |
| `speaker_id` | `str` | ID người nói/nguồn bài nói để kiểm tra không giao nhau |
| `transcript` | `str` | Văn bản tham chiếu đã chuẩn hóa cơ bản |
| `split` | `str` | `train` / `val` / `test` |

### 1.3. Quy chuẩn Tensor & Output thí nghiệm
- **Batch từ `VSRDataset` / `collate_fn`:**
  - `videos`: `FloatTensor (B, 1, T, 88, 88)`
  - `video_lens`: `LongTensor (B,)`
  - `tgt_in`: `LongTensor (B, L)` — chuỗi `[BOS, y_1, ..., y_n]` (pad bằng `PAD`)
  - `tgt_out`: `LongTensor (B, L)` — chuỗi `[y_1, ..., y_n, EOS]` (pad bằng `PAD`, dịch đúng 1 bước)
  - `tgt_lens`: `LongTensor (B,)`
- **Interface giữa các block của mô hình (`B0`, `P0`, `P1`):**
  ```text
  Frontend.forward(videos, video_lens)            -> feats (B, T', D_vis), out_lens (B,)
  Encoder.forward(feats, out_lens)                -> enc_out (B, T', D_enc), enc_mask (B, T')
  Decoder.forward(enc_out, enc_mask, tgt_in)      -> logits (B, L, V)
  Decoder.greedy_decode(enc_out, enc_mask, max_l) -> pred_ids (B, L_pred)
  ```
- **Thư mục kết quả mỗi lần chạy:**
  ```text
  runs/
  └── <exp_name>_seed<S>/
      ├── config.yaml                  # cấu hình, seed, nguồn checkpoint, dữ liệu đã học
      ├── best.pt                      # checkpoint tốt nhất trên val
      ├── predictions_val.jsonl        # mỗi dòng: {"id", "ref", "hyp", "infer_ms"}
      ├── predictions_test.jsonl       # mỗi dòng: {"id", "ref", "hyp", "infer_ms"}
      ├── eval_report.json             # WER, CER, tổng S/D/I
      ├── error_samples.jsonl          # các ví dụ đúng/sai tiêu biểu
      └── resource.json                # peak_vram_mb, train_sec, preprocess_sec, infer_sec, params
  ```

**Lưu ý:** Kích thức frame đưa vào model cũng chỉ là minh họa thôi, cần chạy test nhiều lần để xác định xem kích thước nào tối ưu về perforceman và thời gian train và chạy realtime.

---

## 2. Phân chia task code cho 3 thành viên

### Thành viên 1: Nguyễn Đức Anh — Data, Preprocess ROI, Dataset/Tokenizer & Evaluation

| Mã | File / Module cần code | Công việc code cụ thể | Done |
| :--- | :--- | :--- | :--- |
| **T1-1** | `scripts/inspect_data.py` | Quét `lrs3/trainval`, `lrs3/test` (bỏ qua `pretrain/` giai đoạn đầu) và `grid`: kiểm tra video lỗi, thiếu transcript, clip trùng; xuất `data/manifests/error_list.csv`. | Xuất báo cáo số clip hợp lệ & file lỗi. |
| **T1-2** | `scripts/build_manifest.py` | Tách `val` khỏi `trainval` (không giao `speaker_id`); lấy mẫu cố định theo `seed` tạo `overfit_16.tsv`, `train_1h.tsv`, `train_5h.tsv`, `train_10h.tsv` (`5h ⊂ 10h`), `val.tsv`, `test.tsv` (từ `lrs3/test`). | Sinh đủ bộ `.tsv` đúng schema mục 1.2. |
| **T1-3** | `src/preprocess/mouth_roi.py`<br>`scripts/extract_roi.py` | Phát hiện mặt, căn chỉnh landmarks, cắt ROI môi `(T, 96, 96)` grayscale ở `25 FPS` tương thích `B1`; đo riêng `preprocess_sec` và xuất ảnh mẫu kiểm tra trực quan. | Tạo xong ROI cho `overfit_16`, `1h`, `5h`, `val`, `test`; kiểm tra mắt không lệch miệng. |
| **T1-4** | `src/data/tokenizer.py` | Code `CharTokenizer` (nên code nhiều loại tokenizer để tiện sau này benchmark): build từ điển ký tự từ nhãn `train` + `PAD, BOS, EOS, UNK`; hàm `encode()`, `decode()`, lưu/load `vocab.json`. | Unit test `decode(encode(s)) == s` pass. |
| **T1-5** | `src/data/dataset.py` | Code `VSRDataset` (load `.npy` ROI, crop `88×88`, normalize) và `collate_fn` trả đúng 5 tensor ở mục 1.3. | Load pass với `batch_size=1` và `batch_size>1`, không lệch padding/dịch nhãn. |
| **T1-6** | `src/eval/metrics.py`<br>`scripts/evaluate.py` | Chuẩn hóa văn bản dùng chung; tính WER toàn tập `(S+D+I)/N`, CER, tổng `S/D/I` (không bỏ mẫu thất bại âm thầm); xuất `eval_report.json` và `error_samples.jsonl`. | Chấm thống nhất được mọi file `predictions_*.jsonl` của `B0` và `B1`. |
| **T1-7** *(Sau GĐ đầu — P2)* | `src/preprocess/preprocess_p2.py` | Code 1 cải tiến preprocess độc lập (xuất sang `data/processed/roi_p2/`) bật/tắt bằng flag config. | Đối chứng có/không có `P2` trên cùng cấu hình model. |

---

### Thành viên 2: Nguyễn Trí Anh — Visual Frontend, BiGRU Encoder, Seq2Seq Wrapper, Training Engine & `P1`

| Mã | File / Module cần code | Công việc code cụ thể | Done |
| :--- | :--- | :--- | :--- |
| **T2-1** | `src/models/frontend/cnn_3d_2d.py` | Code `Conv3D2DFrontend`: lớp `Conv3D` trích đặc trưng không gian–thời gian + `CNN 2D` theo từng frame, xuất `feats (B, T', D_vis)` và `out_lens`. | Pass unit test forward/backward với `(1, 1, T, 88, 88)`. |
| **T2-2** | `src/models/encoder/bigru_encoder.py` | Code `BiGRUEncoder`: BiGRU 2 tầng, `hidden_size=128`/chiều (`D_enc=256`), dùng `pack_padded_sequence` theo `out_lens` và tạo `enc_mask`. | Pass unit test trả đúng `enc_out (B, T', 256)` và `enc_mask (B, T')`. |
| **T2-3** | `src/models/vsr_seq2seq.py` | Code `VSRSeq2Seq(frontend, encoder, decoder)` lắp ghép từ `config.yaml` (gắn `Frontend`/`Encoder` của TV2 với `Decoder` của TV3); sau này đổi `P0/P1` chỉ sửa YAML. | Forward (teacher forcing) & `greedy_decode()` chạy thông suốt khi ghép với TV3. |
| **T2-4** | `src/train/trainer.py`<br>`scripts/train_b0.py`<br>`configs/b0_gru.yaml`<br>`configs/b0_lstm.yaml` | Code vòng train dùng `CrossEntropyLoss(ignore_index=PAD)`, `batch_size=1`, mixed precision (`AMP`), gradient accumulation, lưu best checkpoint theo `val`, xuất `predictions_*.jsonl` và `resource.json` (gọi profiler của TV3). | Chạy không lỗi trên dummy batch và kiểm tra giảm loss. |
| **T2-5** | Chạy thực nghiệm `B0-G` & `B0-L` | Chạy `overfit_16.tsv` (xác nhận mô hình học được) → `pilot 1h` cho `B0-G` → benchmark `B0-G` và `B0-L` trên cùng tập con `5h` (và `10h` nếu đủ tài nguyên). | Có checkpoint, `predictions_test.jsonl` và `resource.json` cho `B0-G` & `B0-L`. |
| **T2-6** *(Sau GĐ đầu — P1)* | `src/models/frontend/video_vit.py`<br>`configs/p1_vit_conformer.yaml` | Code `VideoViTFrontend` nhận `(B, 1, T, 88, 88)` trả `(B, T', D_vis), out_lens` thay drop-in cho `Conv3D2DFrontend`. | Gắn vào `VSRSeq2Seq` chạy được forward/backward và train trên tập con. |

---

### Thành viên 3: Nguyễn Thành Luân — Attention & RNN Decoder (`B0`), Nhánh `B1` (`AV-HuBERT`), Benchmark Runner & `P0`

| Mã | File / Module cần code | Công việc code cụ thể | Done |
| :--- | :--- | :--- | :--- |
| **T3-1** | `src/utils/seed.py`<br>`src/utils/profiler.py`<br>`src/utils/io.py` | Code cố định `seed` toàn cục; đo `peak_vram_mb` (`torch.cuda.max_memory_allocated`) và wall-clock time tách riêng preprocess/train/infer; helper ghi/đọc `predictions_*.jsonl` và `resource.json`. | TV1 và TV2 import dùng chung được ngay từ đầu. |
| **T3-2** | `src/models/decoder/attention.py` | Code `AdditiveAttention` (Bahdanau): nhận `decoder_hidden`, `enc_out`, `enc_mask`; che vị trí padding bằng `-inf` trước softmax. | Unit test: tổng trọng số attention = 1 và = 0 tại vị trí padding. |
| **T3-3** | `src/models/decoder/rnn_decoder.py` | Code `RNNDecoder(cell_type="gru" \| "lstm")`: 1 chiều, 2 tầng, `hidden_size=256`, tích hợp `AdditiveAttention`; cài `forward()` (teacher forcing) và `greedy_decode()` (`BOS → EOS`, `max_len`) phục vụ cả `B0-G` và `B0-L`. | Pass unit test cho cả `"gru"` và `"lstm"`, bàn giao ghép vào `VSRSeq2Seq` của TV2. |
| **T3-4** | `src/models/b1_avhubert/infer_wrapper.py`<br>`scripts/infer_b1.py`<br>`configs/b1_pretrained.yaml` | Cài môi trường `av_hubert` chính thức, load đúng checkpoint VSR có sẵn + tokenizer gốc, chạy video-only trên tập kiểm tra nhỏ (dùng ROI từ `T1-3`), xuất `predictions_*.jsonl` và `resource.json`. | Có mốc transcript, WER/CER (qua `T1-6`) và đo VRAM/latency của `B1`. |
| **T3-5** | `scripts/finetune_b1.py`<br>`configs/b1_finetune.yaml` | Code fine-tune `B1` từ **checkpoint encoder tự giám sát** phù hợp + học decoder trên đúng manifest `5h`/`10h` của `T1-2` (nếu tài nguyên cho phép); ghi rõ dữ liệu tiền huấn luyện. | Xuất checkpoint, `predictions_test.jsonl` và `resource.json` đúng chuẩn. |
| **T3-6** | `scripts/run_multiseed.py`<br>`scripts/aggregate_benchmark.py` | Script lặp nhiều `seed` cho cấu hình chính (`B0-G`, `B0-L`, `B1`) và gom toàn bộ `eval_report.json` + `resource.json` thành bảng so sánh cuối (`giờ train`, `nguồn khởi tạo`, `WER`, `CER`, `S/D/I`, `VRAM`, `thời gian`). | Xuất bảng so sánh Markdown/CSV để chốt decoder trên `val`. |
| **T3-7** *(Sau GĐ đầu — P0)* | `src/models/encoder/conformer_encoder.py`<br>`configs/p0_conformer.yaml` | Code `ConformerEncoder` nhận `(B, T', D_vis), out_lens` trả `(B, T', D_enc), enc_mask` thay drop-in cho `BiGRUEncoder`. | Gắn vào `VSRSeq2Seq` (giữ CNN + decoder đã chốt) và benchmark đối chứng với `B0`. |

---

## 3. Thứ tự ghép code giữa 3 thành viên

1. **Làm song song ngay ngày đầu:**
   - **TV1 (Đức Anh):** `T1-1 → T1-5` (manifest + ROI + tokenizer + dataset).
   - **TV2 (Trí Anh):** `T2-1, T2-2` (`Conv3D2DFrontend` + `BiGRUEncoder`) + khung `T2-3, T2-4`.
   - **TV3 (Luân):** `T3-1` (utils/profiler) → `T3-2, T3-3` (`AdditiveAttention` + `RNNDecoder` GRU/LSTM) → `T3-4` (`B1` có sẵn).
2. **Ghép mốc 1 (Chạy được `B0-G` & `B1`):**
   - TV2 ghép `T3-2, T3-3` của TV3 vào `VSRSeq2Seq` + `T1-4, T1-5` của TV1 → chạy `overfit_16` & `pilot 1h` cho `B0-G`.
   - TV3 ghép ROI `T1-3` vào `T3-4` → chạy mốc `B1` có sẵn; TV1 chấm điểm bằng `T1-6`.
3. **Ghép mốc 2 (Benchmark `5h/10h` & chốt decoder):**
   - TV2 chạy `B0-G` vs `B0-L`; TV3 chạy fine-tune `B1` (nếu đủ tài nguyên); TV1 chạy `T1-6` chấm & lọc ví dụ lỗi; TV3 chạy `T3-6` tổng hợp bảng chốt decoder.
4. **Ghép mốc 3 (Giai đoạn sau — mở rộng từng nhánh độc lập):**
   - TV3 gắn `P0` (`ConformerEncoder`) → TV2 gắn `P1` (`VideoViTFrontend`) → TV1 gắn `P2` (`preprocess_p2`).
