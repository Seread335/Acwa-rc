# ACWA-Sense 0.4

**Bộ nhớ nghe nhìn có khả năng học dành cho mô hình AI đa phương thức.**

[Mã nguồn và cài đặt (English)](README.md) · [Kết quả nghiên cứu](RESULTS.md) · [Bài test thực tế](tests/practical_review.py)

ACWA-Sense nghiên cứu cách AI ghi nhớ, truy xuất và suy luận dựa trên thông tin giác quan. Mô hình tiếp nhận đặc trưng hình ảnh và âm thanh trực tiếp từ bộ mã hóa của Qwen Omni, không cần chuyển âm thanh thành văn bản.

Phiên bản 0.4 là bản nghiên cứu có thể chạy thử: tạo bộ nhớ từ một video, tìm khoảng thời gian xảy ra sự kiện và so sánh khả năng trả lời câu hỏi ba lựa chọn.

## Cấu trúc

```text
Video + âm thanh
        ↓
Bộ mã hóa nghe nhìn Qwen Omni (giữ nguyên trọng số)
        ↓
Token giác quan có mốc thời gian
        ↓
Bộ nhớ ACWA đã huấn luyện
        ├── Tìm đoạn sự kiện
        └── Hỏi đáp từ bộ nhớ
```

| Thành phần | Số tham số |
| --- | ---: |
| Qwen Omni Thinker (giữ nguyên) | 4.703.464.448 |
| Lõi ACWA | 40.771/mạng |
| Ba mạng ACWA trong ensemble | 122.313 |

## Cấu hình và cài đặt

Khuyến nghị Linux x86-64, Python 3.12, FFmpeg/FFprobe, curl, RAM từ 12 GB, ổ đĩa trống ít nhất 18 GB. Không bắt buộc GPU. Windows/WSL2 chưa được kiểm chứng.

```bash
git clone --branch sense-0.4 https://github.com/Seread335/Acwa-rc.git
cd Acwa-rc
sh SETUP-LINUX.sh
source .venv/bin/activate
```

Chương trình tự tải và xác minh khoảng 10 GB trọng số Qwen chính thức. Video đầu vào dài 7–23 giây, có âm thanh.

```bash
python reviewer_cli.py ingest --video video.mp4 --cache cache/my-video
python reviewer_cli.py list-events
python reviewer_cli.py search --cache cache/my-video \
  --event "sound: Interaction:hitting"
python reviewer_cli.py compare --cache cache/my-video \
  --question "What happened to the object?" \
  --choices "It moved" "It stayed still" "It disappeared"
```

Lệnh cuối là ví dụ cách nhập câu hỏi, không phải số liệu thực nghiệm. Mọi xử lý và bộ nhớ đều lưu trên máy người dùng.

## Kết quả kiểm chứng

80 video thật thuộc Perception Test, gồm 48 huấn luyện, 16 phát triển và 16 kiểm tra giữ riêng. Tổng cộng 308 câu hỏi chính thức và 77.749 token giác quan.

| Kiểm tra giữ riêng | ACWA | Đối chứng mạnh nhất |
| --- | ---: | ---: |
| Tìm đúng khoảng sự kiện | 46/74 (62,2%) | 46/74 |
| Hỏi đáp ba lựa chọn | 37/63 (58,7%) | 39/63 |
| Hỏi đáp Omni nguyên bản | — | 36/63 (57,1%) |

Chưa chứng minh ACWA vượt đối chứng mạnh nhất. Xem [báo cáo đầy đủ](RESULTS.md).

## Bài test sử dụng thực tế

**Điểm tổng: 68.8/100 (6.9/10).** Quá trình cài đặt và tất cả chức năng chạy thành công, nhưng độ chính xác còn thấp.

| Kiểm tra 3 video thật chưa dùng | Kết quả |
| --- | ---: |
| Hỏi đáp: ACWA / Omni gốc / chỉ câu hỏi | 7/11 / 9/11 / 7/11 |
| Tìm đúng khoảng thời gian sự kiện | 2/6 |
| Cài đặt sạch | 10 phút 15 giây |
| Nhập video lần đầu, tải model | 88.17 giây |
| So sánh câu hỏi lần đầu, tải model | 93.03 giây |
| Tìm sự kiện trong bộ nhớ (trung vị) | 2.12 giây |
| Hỏi đáp khi model đã tải (trung vị) | 12.10 giây |
| RAM tối đa của tiến trình | 7.36 GiB |

Bài test dùng Linux x86-64, 9 CPU logic khả dụng, không GPU. Tổng thời lượng nguồn 51.50 giây. Thang điểm được khóa trước khi chạy: 40 điểm hỏi đáp, 25 tìm sự kiện, 15 chức năng, 20 tốc độ và tài nguyên. Đây là bài kiểm tra minh họa, không phải điểm đánh giá tổng quát. Xem [chi tiết bài test](tests/PRACTICAL-RESULTS.md).

Chạy lại bài test:

```bash
python tests/practical_review.py
```

Chương trình tải ba video thật cùng nhãn gốc của nhà phát hành, kiểm tra mã băm và trực tiếp thử mã nguồn công khai. Không huấn luyện lại hoặc dùng dữ liệu sinh nhân tạo. Báo cáo được lưu tại `cache/practical-review/practical-report.json`.

## Giới hạn

- Xử lý video ngoại tuyến, lấy mẫu khoảng 1 khung/giây; âm thanh được xử lý trực tiếp.
- Tìm kiếm trong 45 nhãn hành động và âm thanh, các khoảng thời gian khoảng hai giây; điểm số chưa hiệu chuẩn thành xác suất xảy ra sự kiện.
- Chưa tái dựng hoặc hiểu hoàn chỉnh không gian 3D; ACWA hiện là bộ nhớ học được trên mô hình nền.
- Kho mã không phân phối video nguồn hoặc trọng số Qwen.

Dành cho nghiên cứu và đánh giá phi thương mại theo [Qwen Research License](LICENSE-QWEN.txt). Dữ liệu tham chiếu: [Perception Test](https://github.com/google-deepmind/perception_test) (CC BY 4.0).
