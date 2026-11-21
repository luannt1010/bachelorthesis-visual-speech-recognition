# Kế hoạch triển khai VSR — giai đoạn đầu

## 1. Mục tiêu

Xây dựng hệ thống **video khẩu hình → văn bản tiếng Anh**, chỉ dùng video khi suy luận. Dữ liệu hiện có: **LRS3 và GRID**.

Giai đoạn đầu cần chạy được baseline, đối chiếu AV-HuBERT và có kết quả benchmark trên dữ liệu nhỏ. Conformer, ViT và cải tiến preprocess được thực hiện sau khi pipeline ổn định.

## 2. Ba nhóm cấu hình

| Nhóm | Cấu hình | Mục đích |
| --- | --- | --- |
| **B0 — Baseline** | CNN/3D-CNN → BiGRU encoder → Attention + GRU hoặc LSTM decoder | Baseline Seq2Seq dựa trên RNN |
| **B1 — AV-HuBERT** | AV-HuBERT encoder → Transformer decoder gốc | Đối chiếu biểu diễn tiền huấn luyện |
| **P — Cải tiến** | Video ViT → Conformer encoder → decoder RNN/Transformer đã chọn | Khảo sát thay đổi kiến trúc |

**B0-G** dùng GRU decoder; **B0-L** dùng LSTM decoder, giữ cùng CNN và BiGRU encoder. Chạy GRU trước, sau đó đối chiếu LSTM nếu đủ ngân sách. Seq2Seq gồm encoder và decoder; Conformer trong cấu hình P thuộc encoder.

Để xác định nguồn cải thiện, triển khai P theo thứ tự:

1. **P0:** giữ CNN và decoder của baseline đã chọn, thay BiGRU bằng Conformer.
2. **P1:** giữ Conformer và decoder, thay CNN bằng Video ViT.
3. **P2:** chọn một cấu hình, thêm một cải tiến preprocess và so sánh có/không có cải tiến đó.

## 3. Chiến lược benchmark trên tập con

**Chỉ train/fine-tune trên một phần dữ liệu train để tiết kiệm tài nguyên; không huấn luyện trên toàn bộ LRS3 trong kế hoạch hiện tại.**

| Mức | Quy mô đề xuất | Vai trò |
| --- | --- | --- |
| Kiểm tra mô hình | 8–16 clip ngắn | Xác nhận mô hình học được tập nhỏ |
| Pilot | Khoảng 1 giờ train | Kiểm tra bộ nhớ, tốc độ và pipeline |
| Benchmark ban đầu | Khoảng 5 giờ train | So sánh các cấu hình trong cùng điều kiện |
| Mở rộng tùy tài nguyên | Khoảng 10 giờ train | Kiểm tra ảnh hưởng của lượng dữ liệu |

Các mức giờ là điểm khởi đầu, chốt sau pilot. Không bắt buộc chạy cả mức 5 và 10 giờ nếu chi phí quá lớn.

**Cách tạo và sử dụng tập con:**

- Chỉ lấy từ train, chọn cố định bằng seed; phân bố nhiều người nói/nguồn bài nói và độ dài câu. Nếu dùng cả hai mức, tập 5 giờ nằm trong tập 10 giờ.
- Lưu manifest gồm ID, đường dẫn, transcript, thời lượng và split; dùng đúng cùng tập con cho mọi cấu hình tại mỗi mức dữ liệu.
- Tách validation khỏi train trước khi lấy tập con; giữ validation/test cố định giữa các thí nghiệm và kiểm tra giao nhau theo người nói/nguồn khi có metadata.
- Chọn checkpoint và siêu tham số bằng validation. Ưu tiên đánh giá cuối trên toàn bộ test chính thức dù chỉ train tập nhỏ. Nếu phải dùng test con, chọn trước và ghi rõ phạm vi.
- GRID dùng để kiểm tra pipeline hoặc làm benchmark riêng; không gộp điểm GRID với LRS3.

**Lưu ý với B1:** checkpoint VSR đã fine-tune sẵn dùng làm mốc tham khảo, phải ghi dữ liệu đã học. Muốn gọi là thí nghiệm fine-tune với 5/10 giờ nhãn, cần bắt đầu từ checkpoint encoder tự giám sát phù hợp, học decoder trên tập con đó và công bố dữ liệu tiền huấn luyện. Không coi checkpoint đã học toàn bộ nhãn LRS3 là mô hình chỉ dùng 5/10 giờ nhãn.

## 4. Các bước thực hiện

| Bước | Công việc chính | Đầu ra cần có |
| --- | --- | --- |
| **1. Kiểm kê dữ liệu** | Kiểm tra video, transcript, split, clip trùng/hỏng và môi trường chạy | Manifest train/val/test, danh sách lỗi |
| **2. Preprocess và đánh giá** | Cắt ROI môi, kiểm tra trực quan; xây bộ chuẩn hóa và tính WER/CER dùng chung | ROI mẫu, script đánh giá |
| **3. Chạy B1 có sẵn** | Cài môi trường chính thức, chọn đúng checkpoint/tokenizer, chạy video-only trên tập kiểm tra nhỏ | Transcript, WER/CER và số đo tài nguyên |
| **4. Triển khai B0-G** | Kiểm tra forward/backward, học 8–16 clip, sau đó pilot 1 giờ | Checkpoint và log pilot |
| **5. Benchmark tập con** | Train B0-G/B0-L trên cùng tập nhỏ; fine-tune B1 nếu tài nguyên cho phép | Bảng kết quả và ví dụ lỗi |
| **6. Chọn hướng tiếp theo** | Chọn decoder bằng validation; quyết định mở rộng dữ liệu hoặc làm P0 | Cấu hình được chốt cho giai đoạn sau |

Khi preprocess B1, giữ FPS, kích thước ROI và normalization tương thích checkpoint gốc. Khi thử preprocess mới, thay riêng thành phần đó. Không cắt tùy ý video rồi giữ transcript cả câu.

## 5. Cấu hình B0 khởi đầu

```text
ROI môi → Conv3D + CNN 2D → BiGRU → Attention → GRU/LSTM decoder → Văn bản
```

- **Encoder:** BiGRU 2 tầng, hidden size 128 mỗi chiều.
- **Decoder:** GRU hoặc LSTM một chiều, 2 tầng, hidden size 256; cùng additive attention.
- **Đầu ra:** ký tự từ nhãn train, thêm PAD/BOS/EOS/UNK; cross-entropy bỏ qua PAD.
- **Train:** teacher forcing; kiểm tra độ dài, padding mask và dịch nhãn đúng một bước.
- **Đánh giá:** sinh tự hồi quy từ BOS đến EOS, bắt đầu bằng greedy decoding.
- **Bộ nhớ:** batch size 1, thử mixed precision và gradient accumulation; đo VRAM trước khi tăng cấu hình. Accumulation không giảm bộ nhớ của một clip đơn lẻ.

Đây là cấu hình thử, chưa bảo đảm vừa VRAM hoặc đạt WER tốt. Chưa học được tập nhỏ thì sửa pipeline trước khi tăng dữ liệu hay thêm mô hình mới.

## 6. Cách so sánh và báo cáo

Theo dõi **WER, CER, lỗi thay thế/xóa/chèn, thời gian train, VRAM đỉnh và thời gian suy luận**; tách thời gian preprocess khỏi thời gian mô hình. Lưu cấu hình, seed, nguồn checkpoint, dự đoán và log cho từng lần chạy.

| Cấu hình | Giờ train/fine-tune | Nguồn khởi tạo | WER | CER | VRAM | Thời gian train |
| --- | --- | --- | --- | --- | --- | --- |
| B0-G | Ghi thực tế | Ghi thực tế | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| B0-L | Cùng tập con B0-G | Cùng chính sách khởi tạo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| B1 | Ghi thực tế hoặc mốc checkpoint có sẵn | Ghi checkpoint và dữ liệu đã học | Chưa đo | Chưa đo | Chưa đo | Chưa đo |

- Dùng cùng quy tắc chuẩn hóa văn bản và bộ đánh giá. WER toàn tập = tổng lỗi / tổng từ tham chiếu; không bỏ các mẫu thất bại âm thầm.
- B0-G/B0-L dùng cùng dữ liệu, encoder, tokenizer, cách giải mã và ngân sách chọn siêu tham số. Các nhánh P giữ decoder đã chọn để đối chứng.
- Khi thay kiến trúc encoder, ghi số tham số, nguồn tiền huấn luyện và ngân sách huấn luyện; cùng tập con chưa đủ để kết luận khác biệt chỉ do kiến trúc.
- Một seed dùng để kiểm tra ban đầu; lặp nhiều seed cho các cấu hình chính trước khi kết luận cải thiện ổn định.
- Báo cáo là **benchmark trong điều kiện ít dữ liệu và tài nguyên hạn chế**. B1 không mặc định là SOTA hiện tại; chênh lệch với checkpoint đã học nhiều dữ liệu hơn chưa chứng minh kiến trúc nào tốt hơn.

## 7. Checklist hoàn thành giai đoạn đầu

- [ ] Có split và tập train con cố định; validation/test tách riêng.
- [ ] Preprocess đúng vùng môi, chạy video-only và tính được WER/CER.
- [ ] Chạy được B1 từ checkpoint và B0-G trên pilot.
- [ ] Có benchmark tập con, log tài nguyên và một số ví dụ đúng/sai.
- [ ] Ghi trạng thái B0-L; chốt decoder và khả năng chuyển sang P0.

Demo upload video, ViT, preprocess cải tiến và hậu xử lý được triển khai sau các mốc trên.

## Tài liệu tham khảo

- [Báo cáo dự án](file pdf).
- [AV-HuBERT: mã nguồn và hướng dẫn chính thức](https://github.com/facebookresearch/av_hubert).
- [Video Transformer front-end](https://arxiv.org/abs/2201.10439).
- [Conformer cho VSR](https://arxiv.org/abs/2302.10915).

-> Tất cả đều là dự kiến ae đồng ý thì triển, tốt thì nối qua tiếng việt nhé
-> Đây chỉ là cách triển khai phần lõi là model chưa tính đến việc tối ưu, deploy...
