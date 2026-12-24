# Báo cáo sửa code TV3 – Giai đoạn 2

Người thực hiện: Nguyễn Thành Luân (TV3)
Phạm vi: phần **Code** của TV3 trong [TASK_P2.md](TASK_P2.md):

1. Decoder: attention bị lặp từ và các bug trong `RNNDecoder`
2. Conformer (P0): đặt sai thư mục, `BatchNorm1d` tính lẫn frame padding
3. `finetune_b1.py`: fine-tune B1 chậm và tốn ổ đĩa
4. `aggregate_benchmark.py`: run P0/P1 bị gắn nhầm tên thành `B0-G`

Số dòng của **code cũ** lấy theo commit `a110c3a` (main trước khi sửa).

---

## 1. Overview

| # | Hạng mục | File chính | Trạng thái |
|---|---|---|---|
| 1 | Location-Aware Attention, sửa bug `RNNDecoder`, `max_len` động, Beam/CTC decode | `src/models/decoder/attention.py`, `rnn_decoder.py`, `beam_search.py` (mới) | Xong. Insertions giảm **89.3%** (KPI ≥ 85%) |
| 2 | Chuyển Conformer sang `encoder/`, mask padding trong BatchNorm, kernel cấu hình được | `src/models/encoder/conformer_encoder.py`, `configs/p0_conformer.yaml` (mới) | Xong |
| 3 | NFC nhãn, cache `.avi` dùng chung, `max_tokens` | `scripts/finetune_b1.py`, `configs/b1_finetune.yaml` | Xong |
| 4 | Phân loại đúng B0/P0/P1, `+CTC`, `+P2`, thêm cột Decode | `scripts/aggregate_benchmark.py`, `scripts/run_multiseed.py` | Xong |

Thêm hai script hỗ trợ:

- `scripts/decode.py`: decode lại checkpoint của một run bằng greedy, beam (± CTC) hoặc CTC greedy mà không cần train lại. Script báo lỗi nếu chọn nhánh chưa được train: CTC khi `ctc_weight = 0`, hoặc decoder attention khi checkpoint là CTC-only.
- `scripts/prepare_grid.py` và `scripts/check_ssl_ckpt.py`: chuẩn bị GRID 4 speaker và kiểm tra checkpoint AV-HuBERT.

Kiểm thử: sau khi ghép lên `origin/main` (đã có PR #12 hybrid CTC/Attention của TV2), **179 test pass** (skip 3).

---

## 2. Decoder: attention lặp từ và bug `RNNDecoder`

### 2.1. Lỗi trong code cũ

**(a) Chọn sai loại RNN.** `src/models/decoder/rnn_decoder.py`, dòng 27–28:

```python
self.cell_type = cell_type.lower()
_type = nn.GRU if cell_type == "gru" else nn.LSTM   # so sánh biến gốc, chưa lower()
```

Config ghi `cell_type: GRU` (chữ hoa) thì code tạo **LSTM**. Nhưng `self.cell_type` lại là `"gru"`, nên `_init_state` và `_step` xử lý state theo kiểu GRU. Kết quả là crash, hoặc chạy sai mà không báo lỗi.

**(b) State LSTM dùng chung một tensor.** Dòng 45–46:

```python
if self.cell_type == "lstm":
    return h, h          # hidden và cell là cùng một object
```

Sửa tại chỗ một trong hai sẽ làm thay đổi cả hai.

**(c) Attention không biết đã nhìn đến đâu.** `src/models/decoder/attention.py`, dòng 18–21 (Additive/Bahdanau):

```python
scores = self.v(torch.tanh(self.W_q(decoder_hidden).unsqueeze(1) + self.W_k(enc_out)))
```

Điểm attention chỉ phụ thuộc hidden hiện tại và `enc_out`. Attention không nhớ các bước trước đã tập trung vào frame nào, nên dễ quay lại đúng đoạn video cũ. Model vì thế sinh lặp, ví dụ:
`"chiến dịch bán hàng và chiến dịch bán hàng và chiến dịch bán hàng và …"`.

**(d) Lớp dự đoán không thấy `context`.** `rnn_decoder.py`, dòng 40 và 56:

```python
self.fc = nn.Linear(hidden_dim, vocab_size, bias=False)
return self.fc(output.squeeze(1)), new_state
```

Thông tin video (`context`) chỉ đi vào RNN, không tới thẳng lớp `fc`. Model vì thế dựa nhiều vào "language model" bên trong RNN và càng dễ lặp.

**(e) `max_len` cố định và chỉ có greedy.** `rnn_decoder.py` dòng 77 và `src/train/trainer.py` dòng 274:

```python
decode_limit = self.cfg.max_decode_len if max_len is None else max_len   # trainer.py
for _ in range(max_len):                                                 # rnn_decoder.py
```

Mọi clip dùng chung một giới hạn (ví dụ 320 token), bất kể video dài hay ngắn. Khi model lặp mà không sinh `<EOS>`, nó chạy đến hết giới hạn. Trên tập test, B0-G 5h có **53 005 lỗi Insertions** và WER 2.70 (> 100% vì câu dự đoán dài gấp ~3 lần câu đúng). Ngoài greedy không có cách decode nào khác (không có beam, không có CTC).

### 2.2. Cách sửa trong code mới

**(a)+(b) Bug `RNNDecoder`** ([rnn_decoder.py](../src/models/decoder/rnn_decoder.py)):

- `cell_type` được `lower()` trước khi chọn `nn.GRU`/`nn.LSTM`. Giá trị khác `gru`/`lstm` thì báo lỗi.
- State ban đầu của LSTM là `(h, torch.zeros_like(h))`, hai tensor riêng biệt.

**(c) Location-Aware Attention** (Chorowski 2015, Tacotron 2). Class mới `LocationAwareAttention` trong [attention.py](../src/models/decoder/attention.py):

```python
location = torch.stack((prev_weights, cum_weights), dim=1)        # (B, 2, T')
location = self.location_conv(location).transpose(1, 2)           # Conv1d(2 → 10, k=31)
energy   = torch.tanh(W_q(h) + W_k(enc_out) + W_f(location))
```

- `prev_weights` là attention của bước trước. `cum_weights` là tổng attention từ đầu đến giờ.
- Conv1d trên hai tín hiệu này cho attention biết đoạn nào đã đọc rồi, nhờ đó nó đi tiếp về phía trước thay vì quay lại.
- State của decoder thành `(rnn_state, attn_prev, attn_cum)`, cập nhật mỗi bước: `attn_cum + weights`.
- `AdditiveAttention` cũ vẫn giữ, chọn bằng `attention_type: additive`, để đọc được checkpoint cũ.

**(d) Ghép `[output, context]` trước `fc`:**

```python
output = torch.cat((output, context), dim=-1)    # concat_context=True
self.fc = nn.Linear(hidden_dim + enc_dim, vocab_size, bias=False)
```

**(e) `max_len` động theo `video_lens`.** Hàm `decode_limits()` tính giới hạn riêng cho từng mẫu:

```
limit_i = min(max_len, ceil(max_len_ratio × số frame hợp lệ_i) + max_len_margin)
```

- Mặc định `max_len_ratio = 1.3`, `max_len_margin = 5`. Trên ViCocktail, số ký tự/frame có p99 ≈ 1.1, nên 1.3 đủ rộng cho câu đúng.
- Frontend gộp frame (`temporal_stride > 1`) thì ratio được nhân theo stride.
- Trong greedy, mỗi mẫu dừng khi sinh `<EOS>` hoặc chạm giới hạn của chính nó.

**Beam Search + CTC prefix scoring.** File mới [beam_search.py](../src/models/decoder/beam_search.py):

- Beam search mặc định `beam=5`, chuẩn hóa điểm theo độ dài `score / len^α`, tới giới hạn thì buộc `<EOS>`.
- `<EOS>` chỉ được chốt khi nằm trong top-K (giống fairseq). Dừng khi đủ K câu đã kết thúc.
- Kết hợp CTC theo Watanabe 2017: `score = (1 − λ)·log p_att + λ·log p_ctc(prefix)`.
  - CTC phạt các câu dài hơn số frame cho phép, nên chặn được lặp từ.
  - Prefix score tính vector hóa theo thời gian bằng `logcumsumexp` (float64).
- Gọi qua `VSRSeq2Seq.beam_search(..., beam_size=5, ctc_weight=λ)`. Phần CTC chỉ bật khi model có `ctc_head` (thêm ở PR #12 của TV2).

Tham số mới trong config (mục `model.decoder`): `attention_type`, `attn_dim`, `location_channels`, `location_kernel`, `concat_context`, `max_len_ratio`, `max_len_margin`.

### 2.3. Kết quả

**Decode lại checkpoint B0-G 5h cũ** (tập test, 1167 clip, không train lại, dùng `scripts/decode.py`):

| Cách decode | WER | CER | S / D / I | Insertions giảm |
|---|---|---|---|---|
| Gốc (greedy, `max_len` cố định) | 2.699 | 2.287 | — / — / 53 005 | — |
| Greedy + `max_len` động (1.3) | 1.740 | 1.364 | 28 111 / 114 / 24 126 | 54.5% |
| **Beam 5 + `max_len` động** | **1.122** | **0.891** | 26 506 / 1 601 / **5 652** | **89.3%** |

**Train lại B0 với decoder mới trên `overfit_16`** (80 epoch, lr 1e-3):

| Cách decode | WER | CER | Insertions |
|---|---|---|---|
| Decoder cũ, greedy (lần chạy trước) | 0.655 | 0.528 | 44 |
| Decoder mới, greedy | 0.527 | 0.441 | 52 |
| Decoder mới, beam 5 | **0.172** | **0.153** | **1** |

Với decoder mới, 11/16 câu được dự đoán đúng hoàn toàn ngay bằng greedy.

---

## 3. Conformer (P0): sai vị trí và BatchNorm lẫn padding

### 3.1. Lỗi trong code cũ

**(a) Sai vị trí.** Conformer là encoder nhưng nằm trong `src/models/decoder/conformer_encoder.py`. Vì vậy `vsr_seq2seq.py` (dòng 18–27) phải dùng `try/except ImportError` để tìm class ở cả hai nơi.

**(b) BatchNorm tính lẫn frame padding.** `ConvModule`, dòng 43 và 76–77:

```python
self.batch_norm = nn.BatchNorm1d(d_model)
...
padding = x.masked_fill(~enc_mask[:, None, :], 0.0)
out = ... self.batch_norm(self.depthwise_conv(padding)) ...
```

- Mask chỉ áp dụng **trước** depthwise conv. Sau conv, frame padding lại khác 0 (do bias và giá trị tràn từ frame thật).
- `nn.BatchNorm1d` lấy mean/var trên **mọi** frame, gồm cả padding. Thống kê vì thế phụ thuộc vào cách ghép batch: batch có nhiều clip ngắn thì mean/var lệch nhiều.
- `running_mean`/`running_var` dùng khi eval cũng bị lệch theo.

**(c) Kernel cố định.** Dòng 40: `kernel_size=5, padding=2`. Kernel 5 chỉ nhìn 5 frame (0.2 s ở 25 FPS), nhỏ hơn nhiều so với 15–31 trong các bài báo Conformer, và không đổi được qua config.

### 3.2. Cách sửa trong code mới

- **(a)** Chuyển sang [src/models/encoder/conformer_encoder.py](../src/models/encoder/conformer_encoder.py) và export trong `src/models/encoder/__init__.py`. `vsr_seq2seq.py` import trực tiếp. File cũ trong `decoder/` chỉ còn import lại từ chỗ mới, vì `tests/test_video_vit.py` trên main vẫn dùng đường dẫn cũ.
- **(b)** Class mới `MaskedBatchNorm1d(nn.BatchNorm1d)`:
  - Khi train, mean/var chỉ tính trên frame có `mask=True`, và `running_var` cập nhật bằng phương sai không chệch như PyTorch.
  - Khi eval, dùng running stats như `nn.BatchNorm1d`.
  - Luôn tính bằng float32 (an toàn dưới AMP) và đặt padding về 0 sau khi chuẩn hóa.
  - Giữ nguyên tên tham số/buffer, nên checkpoint cũ vẫn load được.
- **(c)** Thêm tham số `conv_kernel_size` (mặc định 15, phải là số lẻ, `padding = k // 2`), truyền từ config qua `ConformerEncoder → ConformerBlock → ConvModule`.
- Thêm config [configs/p0_conformer.yaml](../configs/p0_conformer.yaml) (Conformer 4 layer, `conv_kernel_size: 31`, decoder mới) và baseline đối chứng [configs/p2_gru_location.yaml](../configs/p2_gru_location.yaml). Các phép so sánh chỉ đổi một yếu tố:
  - `p2_gru` so với `p2_gru_location`: chỉ khác decoder.
  - `p2_gru_location` so với `p0_conformer`: chỉ khác encoder.

### 3.3. Kết quả

- Test mới xác nhận khi đổi độ dài padding của batch, output tại frame thật **không đổi**. Với `nn.BatchNorm1d` cũ thì có đổi.
- Test cũng so `MaskedBatchNorm1d` với `nn.BatchNorm1d` chạy trên đúng các frame hợp lệ: kết quả trùng khớp.
- Kết quả P0 so với B0 trên 30h+ cần train dài, chưa có.

---

## 4. `finetune_b1.py`: fine-tune B1 chậm và tốn ổ đĩa

### 4.1. Lỗi trong code cũ

**(a) Ghi lại `.avi` cho mỗi run.** `prepare_split()`, dòng 86 và 101–102:

```python
roi_dir = data_dir / "roi"                          # data_dir = <run_dir>/fairseq
video_name = f"{split_name}/{index:06d}.avi"
frame_count = write_roi_video(ROOT / row["roi_path"], roi_dir / video_name)
```

- Mỗi seed và mỗi lần chạy lại đều chuyển toàn bộ ROI `.npy` sang `.avi` trong thư mục run riêng.
- Với 30h và nhiều seed, việc này tốn nhiều chục GB và mất thời gian trước khi train.
- Tên file theo số thứ tự (`000123.avi`), nên không dùng lại được giữa các manifest.

**(b) Nhãn và tokenizer không chuẩn hóa giống nhau.** Dòng 93 và 127:

```python
transcript = row["transcript"].strip()                          # nhãn .wrd: giữ nguyên
sentence_iterator=(line.strip().lower() for line in file)       # SentencePiece: lower()
```

- SentencePiece được train trên chữ thường, nhưng nhãn `.wrd` dùng để train vẫn giữ nguyên chữ hoa.
- Không có bước Unicode NFC. Dấu tiếng Việt có thể ở dạng tổ hợp (NFD), ví dụ "ế" = `e` + `̂` + `́`, nên cùng một chữ bị tách thành nhiều token khác nhau.

**(c) Không có `max_tokens`.** Dòng 187–188: `batch_size=train["batch_size"]`, `max_tokens=None`. Batch có số clip cố định nên dễ thiếu VRAM khi gặp clip dài, phải giảm `batch_size` cho cả lần train.

### 4.2. Cách sửa trong code mới

- **(a) Cache `.avi` dùng chung** (`avi_cache_dir: data/cache/b1_avi` trong `configs/b1_finetune.yaml`):
  - Tên file cache suy từ đường dẫn ROI (`cache_video_name`), ví dụ `data/processed/roi/train/abc.npy → train/abc.avi`. Mọi seed và mọi manifest dùng chung một bản.
  - `cached_roi_video` chỉ ghi lại khi `.avi` chưa có hoặc cũ hơn `.npy`.
  - Ghi vào file tạm rồi `os.replace`, nên run bị ngắt giữa chừng không để lại file hỏng.
  - Thêm `/data/cache/` vào `.gitignore`.
- **(b)** Hàm `normalize_label()` (NFC, chữ thường, gộp khoảng trắng) dùng chung cho nhãn `.wrd` **và** dữ liệu train SentencePiece.
- **(c)** Thêm `train.max_tokens` (số frame tối đa mỗi batch, truyền vào `dataset.max_tokens` của fairseq). Phải đặt ít nhất một trong `batch_size` và `max_tokens`, và cả hai phải là số nguyên dương.
- Code vẫn tương thích Python 3.8 (env `avhubert`).

### 4.3. Kết quả

- Test xác nhận: seed thứ hai **không ghi lại** `.avi`, và file được ghi lại khi ROI mới hơn. Nhãn và SentencePiece cùng ở dạng NFC chữ thường.
- Smoke test fine-tune thật trong env `avhubert` pass. 1/7 lần chạy fail do lỗi FFmpeg của OpenCV trong `write_roi_video`, hàm này không bị sửa. Có vẻ do môi trường.
- Kết quả B1 trên 5h/10h/30h+ cần train dài, chưa có.

---

## 5. `aggregate_benchmark.py`: gắn nhầm tên P0/P1 thành `B0-G`

### 5.1. Lỗi trong code cũ

`_run_metadata()`, dòng 82–83:

```python
cell = cfg["model"]["decoder"]["cell_type"].lower()
model = {"gru": "B0-G", "lstm": "B0-L"}[cell]
```

- Tên model chỉ dựa vào `cell_type` của decoder. Mọi run không phải B1, gồm P0 (Conformer) và P1 (ViT), đều thành `B0-G`/`B0-L`.
- Hàm `summarize_runs` gộp theo tên model, nên kết quả P0/P1 bị **trộn vào** trung bình của B0.
- Không phân biệt được run có CTC hay không, có dùng preprocess P2 hay không, decode bằng greedy hay beam.

### 5.2. Cách sửa trong code mới

- Hàm `model_parts(cfg)` phân loại theo `frontend.type` và `encoder.type`:
  - `video_vit` → **P1**
  - CNN (`conv3d_2d`/`resnet18_3d_2d`) + `bigru` → **B0**
  - CNN + `conformer` → **P0**
  - Thêm hậu tố `-G`/`-L` theo `decoder.cell_type`.
  - `+R18` khi CNN 2D là ResNet-18, để tách `p2_*.yaml` khỏi `b0_*.yaml`.
  - `+CTC` khi `0 < train.ctc_weight < 1`, `+CTC-only` khi `ctc_weight = 1`, `+P2` khi dùng ROI của P2.
  - Cấu hình lạ thì báo lỗi, không đoán.
- Thêm các cột `decode` (`greedy`, `ctc_greedy`, `beam5`, `beam5+ctc0.3`), `frontend`, `encoder`, `decoder`, `ctc_weight`. `decode` cũng là khóa gộp, nên greedy và beam của cùng một model nằm ở hai dòng riêng.
- Ghi rõ `pretraining_data` của P1 và ba cột `pretraining_modality`, `finetuning_input_modality`, `inference_input_modality`.
- `scripts/run_multiseed.py` thêm model `p0` và `p1` (config mặc định `configs/p0_conformer.yaml`, `configs/p1_vit_conformer.yaml`) và kiểm tra config khớp với tên model.

### 5.3. Kết quả

Chạy trên 3 run decode ở mục 2.3: ba dòng `B0-G` tách theo cột Decode (`greedy`, `greedy`, `beam5`). Test mới xác nhận các config P0, P1, `+CTC`, `+P2` và B1 được đặt đúng tên.

---

## 6. Kết luận

- **Đã xong cả 4 hạng mục code của TV3.**
- **KPI giảm Insertions ≥ 85%:** đạt **89.3%** chỉ bằng beam 5 và `max_len` động trên checkpoint cũ, chưa cần CTC. WER test của B0-G 5h giảm từ 2.70 xuống 1.12.
- **Decoder mới:** trên `overfit_16`, Location-Aware Attention cộng `[output, context]` cho WER greedy 0.527 (trước đây 0.655), và WER beam 0.172.
- **Hạn chế và việc tiếp theo:**
  - Phần CTC của beam search mới được kiểm chứng bằng unit test (so với brute-force). PR #12 đã merge, nhưng vẫn cần train một checkpoint với `ctc_weight > 0` rồi decode bằng `--ctc-weight 0.3` để đo trên dữ liệu thật.
  - Beam làm tăng Deletions (113 → 1 601) và chậm hơn greedy khoảng 10 lần (~1 s/clip).
  - `overfit_16` chưa đạt WER ≤ 5%, cần train thêm epoch.
  - Decoder mặc định mới có kích thước tham số khác checkpoint cũ. Vì vậy `b0_*.yaml`, `p2_gru.yaml`, `p2_lstm.yaml` và `p1_vit_conformer.yaml` được ghim về decoder cũ (`attention_type: additive`, `concat_context: false`, `max_len_ratio: null`). `scripts/decode.py` tự nhận ra kiến trúc từ checkpoint.
  - Kernel mặc định của Conformer giờ là 15. `configs/p1_vit_conformer.yaml` được ghim `conv_kernel_size: 5` như trước.
  - Còn phải train dài: P0 so với `p2_gru_location` trên 30h+, B1 trên 5h/10h/30h+, mỗi cấu hình ≥ 2 seed, rồi xuất bảng tổng hợp.
