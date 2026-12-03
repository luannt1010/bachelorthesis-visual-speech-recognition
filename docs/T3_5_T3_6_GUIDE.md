# Luồng fine-tune B1 và benchmark nhiều seed

T3-5 tạo một lần chạy B1 từ checkpoint encoder tự giám sát, manifest và ROI môi. T3-6 lặp lại quá trình huấn luyện theo seed cho B0-G, B0-L và B1, sau đó gom kết quả chấm điểm và số đo tài nguyên thành bảng. Mỗi lần chạy, gọi tắt là *run*, có thư mục riêng chứa cấu hình và kết quả. [Phân công T3-5 và T3-6](TASK_P1.md#2-phân-chia-task-code-cho-3-thành-viên)

```text
T3-5   manifest + ROI + checkpoint encoder -> fine-tune B1 -> best.pt + predictions + resource.json
T3-6   model × seed -> gọi runner B0 hoặc B1 -> predictions -> evaluator T1-6 -> eval_report.json
       eval_report.json + config.yaml + predictions + resource.json -> CSV và Markdown
```

## T3-5 Fine-tune B1 cho một seed

### Cấu hình đầu vào

`b1_finetune.yaml` mặc định dùng seed `42`, thiết bị `cuda:0`, `train_5h.tsv` và hai manifest `val.tsv`, `test.tsv`. Đường dẫn dữ liệu tương đối được tính từ gốc repo. ROI đầu vào là file `.npy` grayscale `uint8` có shape `(T, 96, 96)` với `T` là số frame. `train` và `val` cần `num_frames` để đối chiếu với ROI. Các manifest cần có `id`, `roi_path`, `transcript` và `split`. [Cấu hình B1](../configs/b1_finetune.yaml) · [Chuẩn manifest](TASK_P1.md#12-schema-manifest-tsv-phân-tách-bằng-tab)

| Trường | Vai trò |
| --- | --- |
| `encoder_checkpoint`, `pretraining_data` | Điểm khởi tạo và nguồn tiền huấn luyện ghi vào kết quả. Mặc định là encoder AV-HuBERT Base tự giám sát trên LRS3, file `base_lrs3_iter5.pt`. |
| `avhubert_user_dir`, `fairseq_recipe` | Vị trí đăng ký model/task của AV-HuBERT và tên recipe Fairseq. Recipe `base_lrs3_30h` cung cấp kiến trúc và thiết lập gốc. Trọng số nạp lúc train do `encoder_checkpoint` quyết định. |
| `vocab_size` | Kích thước từ vựng SentencePiece mục tiêu. Tập train nhỏ có thể sinh từ vựng nhỏ hơn. |
| `train` | Batch size, số worker, tích lũy gradient, learning rate, warmup, số update tối đa và FP16. `freeze_finetune_updates` là số update đầu chỉ huấn luyện decoder. Warmup và số update đóng băng encoder đều phải nhỏ hơn `max_update`. |
| `generation` | Tham số beam search được wrapper B1 dùng để sinh transcript sau huấn luyện. |
| `run_dir` | Nơi lưu kết quả. Có thể thay bằng `--out_dir` khi gọi script. Runner yêu cầu một thư mục run mới để bảo vệ kết quả đã có. |

### Thứ tự thực thi trong `finetune_b1.py`

`main()` đọc YAML, kiểm tra checkpoint, các manifest và thiết bị, rồi đặt seed. Nó chuẩn bị `train` và `val`, xây tokenizer, huấn luyện và nạp lại checkpoint tốt nhất để suy luận. [Runner fine-tune B1](../scripts/finetune_b1.py)

| Hàm | Đầu vào và kết quả |
| --- | --- |
| `_read_manifest()` | Đọc TSV của dự án và trả về danh sách dòng theo thứ tự gốc. Kiểm tra cột bắt buộc, split và ID clip trùng. |
| `write_roi_video()` | Đọc một ROI `.npy`, kiểm tra shape và dtype, ghi `.avi` bằng codec FFV1 ở 25 FPS, trả về số frame. |
| `prepare_split()` | Dùng `write_roi_video()` cho từng dòng, kiểm tra số frame, rồi trả về đường dẫn cặp file TSV và `.wrd` dành cho Fairseq. `train` của dự án thành `train`, còn `val` thành `valid` trong Fairseq. |
| `build_tokenizer()` | Học SentencePiece unigram từ `train.wrd` sau khi chuyển chữ thường. Trả về đường dẫn `tokenizer.model` và ghi `dict.wrd.txt` theo thứ tự token của cùng model. Fairseq tự thêm bốn token đặc biệt `<s>`, `<pad>`, `</s>`, `<unk>`. |
| `run_training()` | Ghi `fairseq/training.yaml` từ recipe và các thiết lập của run, gọi tiến trình train và trả về `best.pt` cùng số đo train. |
| `_train_worker()` | Đăng ký AV-HuBERT với Fairseq, chạy trainer và ghi `fairseq/train_stats.json`. Worker giữ giá trị VRAM đỉnh qua các lần Fairseq reset bộ đếm CUDA. |
| `export_predictions()` | Dùng wrapper đã nạp `best.pt` để đọc ROI `.npy` gốc và sinh transcript cho từng clip trong manifest `val` hoặc `test`. Trả về tổng thời gian suy luận và VRAM đỉnh của split. |

Một clip `val/01` có 60 frame sẽ tạo `roi/valid/000000.avi` trong `fairseq/`. Dòng đầu của `valid.tsv` là đường dẫn thư mục `roi/`. Dòng tiếp theo gồm ID, đường dẫn video tương đối từ thư mục đó, tên audio giữ chỗ, số frame và số mẫu audio giữ chỗ.

```text
D:/vsr/runs/b1_5h_seed42/fairseq/roi
val/01	valid/000000.avi	unused.wav	60	0
```

Câu tham chiếu của clip nằm ở dòng tương ứng trong `valid.wrd`. Các file nhãn được ghi UTF-8 với xuống dòng LF để khớp cách loader tính vị trí đọc theo byte. Fairseq dùng video ROI của `train` và `valid` khi huấn luyện và tính validation loss. Bước xuất dự đoán dùng ROI `.npy` gốc cho cả `val` lẫn `test`.

`run_training()` đặt `task.modalities` thành video-only và truyền `encoder_checkpoint` vào `model.w2v_path`. Fairseq nạp encoder, tạo decoder Transformer mới rồi chọn checkpoint theo validation loss thấp nhất. Tiến trình train chạy riêng bằng Python chế độ UTF-8. Sau khi Fairseq kết thúc, runner chuyển `fairseq/checkpoint_best.pt` thành `best.pt` và ghi `config.yaml` của run với đường dẫn checkpoint cuối. [Runner fine-tune B1](../scripts/finetune_b1.py) · [Wrapper suy luận B1](../src/models/b1_avhubert/infer_wrapper.py)

### File kết quả và cách đọc

```text
runs/b1_5h_seed42/
├── config.yaml
├── best.pt
├── predictions_val.jsonl
├── predictions_test.jsonl
├── resource.json
└── fairseq/
    ├── train.tsv, train.wrd
    ├── valid.tsv, valid.wrd
    ├── roi/
    ├── tokenizer.model, tokenizer.vocab, dict.wrd.txt
    └── training.yaml, train_stats.json
```

Mỗi dòng trong `predictions_*.jsonl` nối một ID clip với câu tham chiếu `ref` và câu mô hình sinh ra `hyp`. `infer_ms` đo lời gọi `predict_roi()` sau khi file `.npy` đã được nạp.

```json
{"id": "val/01", "ref": "hello world", "hyp": "hello", "infer_ms": 28.5}
```

Trong `resource.json`, `preprocess_sec` đo bước chuyển ROI và tạo tokenizer, `train_sec` đo lời gọi trainer Fairseq trong worker, còn `infer_sec` cộng thời gian suy luận của `val` và `test`. `peak_vram_mb` lấy đỉnh lớn nhất giữa train và hai lượt suy luận, tính bằng MiB. Lượt chạy CPU lưu giá trị `null`. `params` là tổng số tham số mô hình.

Checkpoint ghi cấu hình task trỏ tới tokenizer và từ điển trong `fairseq/`. Giữ các file đó ở đường dẫn mà checkpoint tham chiếu khi nạp lại `best.pt`. Trong `fairseq/training.yaml`, `no_save_optimizer_state` được bật vì `best.pt` phục vụ suy luận và chấm điểm.

Chạy từ gốc repo trong môi trường AV-HuBERT sau khi có checkpoint, manifest và ROI tương ứng.

```powershell
python -m scripts.finetune_b1 --config configs/b1_finetune.yaml
```

## T3-6 Chạy nhiều seed và tổng hợp benchmark

### Tạo và chạy job bằng `run_multiseed.py`

Một *job* là một cặp model và seed. Ví dụ, ba model `b0_gru`, `b0_lstm`, `b1` với hai seed `42` và `43` tạo sáu job chạy tuần tự. Mặc định cả ba nhận cùng `train_5h.tsv`, `val.tsv`, `test.tsv` và viết vào `runs/benchmark_5h/`. Truyền `--train-manifest` để đổi tập train và `--runs-dir` để chỉ định thư mục gốc. [Runner nhiều seed](../scripts/run_multiseed.py)

| Hàm | Vai trò |
| --- | --- |
| `get_args()` và `main()` | Đọc model, seed và đường dẫn. Khi chạy train thật, kiểm tra thư mục đích và các đầu vào sử dụng chung, cùng vocab cho B0 hoặc checkpoint encoder cho B1. |
| `build_jobs()` | Đọc config của mỗi model và tạo lệnh cùng bản config hiệu lực cho từng seed. B0 nhận `--seed` và `--runs-dir`. B1 nhận seed qua YAML và thư mục đích qua `--out_dir`. |
| `run_job()` | Ghi YAML riêng vào `.configs/`, dùng file lock để chặn hai lượt ghi cùng job, gọi runner và kiểm tra `config.yaml`, `resource.json` cùng hai file dự đoán. Khi bật `--dry-run`, hàm chỉ in thư mục đích và lệnh. |
| `evaluate_job()` | Gửi `predictions_<split>.jsonl` cho evaluator được chỉ định. Evaluator ghi vào thư mục tạm và báo cáo được chuyển vào `eval/<split>/` sau khi tạo thành công. Nếu đã có `eval_report.json`, runner dùng lại file đó. |

Xem lệnh cho sáu job mà chưa cần dữ liệu hoặc checkpoint.

```powershell
python -m scripts.run_multiseed --seeds 42 43 --dry-run
```

Khi chạy thật, bỏ `--dry-run`. Dùng `--models b0_gru` để chạy riêng B0-G. Các runner mặc định dùng Python của tiến trình hiện tại. Nếu B0 và B1 ở hai môi trường khác nhau, truyền đường dẫn executable tương ứng qua `--b0-python` và `--b1-python`. Vocab B0 lấy từ `data.vocab_path` của config B0 được chọn.

### Chấm điểm từng split

T1-6 nhận dự đoán và tạo `eval_report.json`. Có thể đặt kết quả đã chấm vào `eval/val/eval_report.json` hoặc `eval/test/eval_report.json` bên trong mỗi thư mục run. Để runner tự gọi evaluator, truyền danh sách đối số thật qua `--eval-command` ở cuối lệnh. Dùng `{predictions}` cho đường dẫn JSONL và `{out_dir}` cho thư mục evaluator ghi `eval_report.json`. Nếu đã có dự đoán, `--evaluate-only` chạy chấm điểm trên các run đó. `--eval-splits val test` chấm cả hai tập và mặc định chỉ chấm `val`. [Yêu cầu evaluator T1-6](TASK_P1.md#2-phân-chia-task-code-cho-3-thành-viên)

Ví dụ một báo cáo validation mà aggregator đọc được.

```json
{"split": "val", "wer": 0.4, "cer": 0.25, "s": 1, "d": 2, "i": 3}
```

`wer` và `cer` là tỷ lệ. `s`, `d` và `i` lần lượt là số từ thay thế, xóa và chèn. Aggregator cũng nhận các tên `substitutions`, `deletions`, `insertions` ở cấp ngoài hoặc trong `word_errors`. Với báo cáo cũ nằm ngay trong thư mục run, trường `split` xác định tập được chấm nếu run có dự đoán cho nhiều split.

### Tổng hợp bằng `aggregate_benchmark.py`

| Hàm | Vai trò |
| --- | --- |
| `main()` | Nhận một thư mục run hoặc thư mục cha chứa nhiều run. Đọc split yêu cầu, mặc định là `val`, rồi gọi ba hàm xử lý bên dưới. |
| `read_run()` | Ghép cấu hình, số đo tài nguyên, dự đoán và báo cáo chấm điểm thành một dòng. Đọc seed và nguồn khởi tạo theo cấu trúc YAML của B0 hoặc B1. |
| `summarize_runs()` | Nhóm các dòng theo model, tên thí nghiệm, manifest, split, nguồn khởi tạo, dữ liệu tiền huấn luyện và tập clip tham chiếu. Tính trung bình theo seed và thêm độ lệch chuẩn mẫu của WER/CER khi có ít nhất hai giá trị. |
| `write_reports()` | Ghi `runs_<split>.csv` với một dòng mỗi run và `summary_<split>.md` với một dòng mỗi nhóm. CSV giữ S/D/I từng run, còn bảng Markdown ghi trung bình S/D/I của nhóm. |

`train_hours` bằng tổng `duration_sec` của manifest train chia cho `3600`. `train_sec` là thời gian máy chạy. `eval_set` là mã SHA-256 của các cặp ID và transcript tham chiếu đã sắp xếp theo ID. Vì vậy, đổi thứ tự các dòng dự đoán vẫn cho cùng mã, còn thay clip hoặc câu tham chiếu sẽ tạo nhóm khác. [Aggregator benchmark](../scripts/aggregate_benchmark.py)

`infer_ms_mean` lấy trung bình `infer_ms` của các clip trong đúng split đang tổng hợp. CSV cũng giữ `infer_sec` theo số đo gốc của runner. B0 đo `infer_sec` quanh khâu xuất dự đoán. B1 tính `infer_sec` từ tổng thời gian gọi `predict_roi()` trong hai split. Khi so latency, hãy đọc `infer_ms_mean` cùng batch size và điều kiện đo của từng runner. [Trainer B0](../src/train/trainer.py) · [Runner fine-tune B1](../scripts/finetune_b1.py)

Sau khi các run có báo cáo chấm điểm, xuất bảng riêng cho từng split.

```powershell
python -m scripts.aggregate_benchmark --runs-dir runs/benchmark_5h --split val
python -m scripts.aggregate_benchmark --runs-dir runs/benchmark_5h --split test
```

Ví dụ hai seed có WER `0.40` và `0.50` sẽ cho `0.4500 ± 0.0707` trong bảng Markdown. Để chọn GRU hoặc LSTM, đối chiếu WER trung bình trên `val` giữa hai cấu hình có cùng manifest train, `eval_set` và bộ seed. Dùng bảng `test` để báo cáo kết quả của cấu hình đã chọn.

## Đọc và chạy bộ test

| File | Ca kiểm thử chính |
| --- | --- |
| `test_finetune_b1.py` | Giả lập OpenCV, SentencePiece, Fairseq và wrapper để kiểm tra thứ tự clip, nhãn UTF-8/LF, dictionary, cấu hình train, checkpoint validation và số đo CUDA qua nhiều lần reset. Một smoke test tùy chọn đọc lại video FFV1 và kiểm tra tokenizer bằng thư viện thật. |
| `test_t3_6_benchmark.py` | Tạo ba cấu hình và hai seed trong thư mục tạm. Kiểm tra dry-run, bảo vệ thư mục đã có, dọn lock khi trainer lỗi, chấm điểm lại sau khi evaluator lỗi và kiểm tra bảng riêng cho `val` và `test`. Evaluator mẫu chạy như một tiến trình Python và ghi báo cáo giả. |

Chạy từng bộ từ gốc repo. Các unit test tạo dữ liệu riêng trong thư mục tạm. [Test B1 fine-tune](../tests/test_finetune_b1.py) · [Test benchmark nhiều seed](../tests/test_t3_6_benchmark.py)

```powershell
python -m unittest discover -s tests -p "test_finetune_b1.py" -v
python -m unittest discover -s tests -p "test_t3_6_benchmark.py" -v
```

Trong môi trường có OpenCV và SentencePiece, bật smoke test T3-5 để kiểm tra số frame và pixel sau khi đọc lại `.avi`, cùng các token ghi vào dictionary.

```powershell
$env:B1_FINETUNE_SMOKE = "1"
python -m unittest discover -s tests -p "test_finetune_b1.py" -v
```
