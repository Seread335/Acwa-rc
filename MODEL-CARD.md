# ACWA-World — Research Preview RC16
**Bản nghiên cứu công khai (chỉ mã và trọng số) | 30/12/2026 | phiên bản Python 0.1.0rc16**

## 1. Ba đầu ra đã đóng gói

| Đầu ra | Nội dung hiện có | Nơi lưu |
|---|---|---|
| Thuật toán | Trạng thái thế giới theo thời gian; hình học stereo và LiDAR, trí nhớ quan sát, chiếu lại 3D, hỗ trợ theo khung, kiểm tra nhân quả/timestamp và dữ liệu thiếu. Chế độ stereo fixed không cần trọng số. | `acwa_world/`; `WorldState`, `StereoSession`, `SensorTokenSession`, `WorldEvidenceReader` |
| Model | Các mạng nhỏ đã huấn luyện thực sự: 3 họ mạng reliability 13→32→1; 2 đầu dự đoán sự kiện âm thanh. Sensor tokenizer là thuật toán số, không phải mạng ngữ nghĩa đã học. | `acwa_world/models/`; lệnh `arkit`, `stereo`, `audio-events` |
| Bộ trọng số + mã | 4 checkpoint NPZ, mã Python, bộ kiểm tra trọng số và hướng dẫn. Bản công khai không chứa dữ liệu gốc hoặc mẫu dẫn xuất. | `acwa_world/`, `evidence/`, `tools/` |

**ACWA là hệ nghiên cứu nhận thức liên tục, chưa phải foundation model, AGI hay một mạng đa giác quan end-to-end.** RC16 không thay thế chuẩn nghiên cứu ổn định ACWA-World-Main 1.21.8. Mỗi đầu vào có bộ xử lý phù hợp; không nối hai loại tín hiệu không cùng miền hoặc không đồng bộ rồi xem như hiểu chung.

## 2. Bộ trọng số thật, kích thước và nguồn học

| Checkpoint | Model | Tham số đã học lưu trong file | Dữ liệu huấn luyện thực |
|---|---|---:|---|
| depth_huber10.npz | LiDAR 481 tham số × 5 seed | 2.405 | 500.000 điểm vật lý ARKitScenes/FARO từ 10 lượt khảo sát |
| stereo_gate.npz | 481 × 5 seed, forest | 2.405 | 235.000 tia tham chiếu máy quét ETH3D thực |
| stereo_multisite.npz | 481 × 5 seed, forest + delivery | 2.405 | 470.000 tia vật lý phân bổ cân bằng 2 cảnh |
| audio_events.npz | Linear 662 + temporal 2.462 | 3.124 | 8 nhóm EPIC-SOUNDS, 397,47 giây âm thanh gốc, 39.755 khung phổ, 767 lịch sử nhân quả |
| **Tổng** | Các đầu độc lập | **10.339** | Không dữ liệu giả trong các lần học đã nêu |

Đếm từ shape tensor thật, không cộng giá trị chuẩn hóa, chỉ số seed hoặc trọng số mô hình bên ngoài. Tổng 10.339 không phải kích cỡ của một mạng kết nối; mỗi lần suy luận chỉ chọn đầu phù hợp, ví dụ 481 hoặc 2.462 tham số. DINO, SSDLite và CAV-MAE từng dùng ở các nghiên cứu trước **không đóng gói, không được tính vào tham số ACWA**. File `evidence/release-manifest.json` liệt kê từng SHA256 và tensor đã học; bản public không kèm mẫu; chạy `python tools/verify_release.py`.

## 3. Luồng suy luận và giới hạn

- **Stereo:** hai ảnh đã hiệu chỉnh + K, R, T, baseline, đồng hồ thật → SGBM hai chiều → điểm 3D thô → trí nhớ các quan sát trước → chiếu lại và kết hợp có điều kiện → bản đồ mét + độ lệch stereo. Chỉ quan sát hiện tại được đưa tiến vào trí nhớ; không biến kết quả suy đoán thành phép đo mới. Mất quan sát được đánh dấu, không tự điền vật thể.
- **LiDAR:** đầu vào gốc ARKitScenes độ sâu 256×192, confidence 0–2, pose và hiệu chuẩn. Đầu 13→32→1 học độ tin cậy của hiện tại/lịch sử, không phải mạng nhận ảnh RGB một camera.
- **Aria:** RGB + hai camera SLAM trước + PCM 16 kHz 8 kênh, pose VIO Basalt cung cấp → stereo, tọa độ, màu chiếu, phổ âm thanh và RMS đồng bộ → trạng thái chung. Không dùng model LiDAR hay audio 24 kHz trái miền. Không đo được ground truth 3D Aria, không có định vị nguồn âm và chưa giải được hiểu ý nghĩa sự kiện chung.
- **Audio học:** WAV PCM gốc stereo 24 kHz có định dạng tương thích hoặc đặc trưng phổ gốc → lịch sử nhân quả → xác suất chú giải onset 0,5 giây trước và hoạt động tại 0,25 giây trước truy vấn. Không chuyển qua văn bản; không phân loại nội dung lời nói, nguồn âm, số người hoặc sự im lặng.
- **Token số chung:** vị trí 3D ước lượng theo ô 5 cm, màu, số tia, số lần quan sát; âm thanh 8×26 đặc trưng số, timestamp, mask thiếu và mã băm nguồn. Token này có thể kết nối model khác qua API, nhưng chưa được chứng minh là embedding ngữ nghĩa đa giác quan.

## 4. Số liệu trung thực

| Bài thử | Kết quả | Diễn giải |
|---|---|---|
| 1.21.8 định vị người nói | 19,25 cm so với hình học 19,56 cm (−1,57%); tìm vật sau che khuất 3/6 | Chưa đạt mục tiêu 10%; bản ổn định cũ, không phải RC16 tích hợp mọi khả năng |
| 1.21.83 dự đoán chuyển động 3D | 1,90 vs 2,30 cm (−17,27%) trên 402 đoạn từ 5 lab độc lập, trọng số giữ nguyên | Kết quả độc lập mạnh trước đây, bài tác vụ riêng; không được cộng vào độ chính xác của gói này |
| LiDAR, 3 cảnh DEV | 2,48586 → 2,30526 cm (−7,27%) | Chưa đạt ngưỡng −10%; không đủ chứng minh vượt baseline tổng quát |
| Stereo forest cùng nguồn DEV | 1,6015→1,3433 px (−16,12%) | Coverage không đạt, không phải kiểm định độc lập |
| Stereo multisite cùng nguồn DEV delivery | 1,26727→1,15893 m (−8,55%); 0,54685→0,51798 px (−5,28%) | Chưa đạt ngưỡng −10% |
| Stereo reserve độc lập RC8 | Sai số mét giảm 4,63% và 15,13%; sai số disparity lại tăng 14,75% và 8,41%, coverage giảm 0,84/2,02 điểm %, chậm hơn | Không đạt; giữ fixed mặc định. Hai cảnh đã dùng một lần, không dùng lại để chỉnh hoặc xác nhận. |
| EPIC-SOUNDS onset F1 held-out | Temporal 51,06% vs baseline 52,66% | Không thắng baseline; head vẫn chạy được, chỉ nghiên cứu |
| Aria | 44.110 token 3D hiện tại/632 token kênh âm thanh; 25.790 ô tích lũy, 4.622 từng quan sát lại | Dữ liệu/thuật toán được kiểm toán; **không** phải độ chính xác so với scanner |
| Aria 40 giây RC15 | 16,28 giây median CPU-only, peak 193.700 KiB (~189 MiB) | Tính cả giải mã, hash, geometry, audio, map, ghi file; 80 truy vấn khoảng 2 Hz nguồn, không phải 30 FPS trực tiếp |
| Aria RC12 & RC14 | Stream RAM giảm ~54,34%; fast median 18,02→15,87 giây (−11,92%) | Cùng dữ liệu development, kết quả số byte-identical; không tăng độ chính xác |

Gói riêng tư ban đầu đã thử one-click chạy lại 8 cặp ảnh thật ETH3D, hai audio head trên đặc trưng PCM thật, và phát lại token số chung của bản ghi Aria. Việc này chứng minh mã và trọng số chạy được, không dùng làm bài kiểm tra độc lập. Xem báo cáo tổng kết `evidence/RC16-validation.md`; nhật ký nghiên cứu đầy đủ không đi kèm bản public. Không có độ chính xác chung duy nhất để báo cho toàn bộ ACWA.

## 5. Phạm vi sử dụng, rủi ro

Chỉ nghiên cứu/kiểm thử tại chỗ; không dùng cho an toàn, robot điều khiển thực tế, tự lái, chẩn đoán hoặc quyết định sinh mạng. Hình học dựa hiệu chuẩn/pose, có thể sai do vật động, thiếu texture, phản xạ, che khuất hoặc sai pose. Trạng thái chồng quan sát vật động có thể nhòe. Khoảng trống không đồng nghĩa với không có vật. Tín hiệu phổ không phải nghĩa âm thanh. Kiểm toán nguồn và số học không chứng minh model hiểu thế giới. Dữ liệu mẫu ETH3D và EPIC-KITCHENS theo điều khoản phi thương mại; Aria là dữ liệu dẫn xuất số của sample chính thức, nguồn/điều khoản áp dụng; không phân phối lại dữ liệu mẫu hoặc khẳng định quyền thương mại.

## 6. Định hướng sau bản bàn giao

Tập trung học độ tin cậy liên tục và trí nhớ vật thể có định danh, tối ưu tính toán theo vùng thay đổi; dùng cảm giác vật lý để kiểm tra giả thuyết thay vì sinh dữ liệu. Đi từ hiệu năng có thật và tập dữ liệu mới độc lập. Chỉ nâng model khi vượt baseline mạnh về cả chất lượng và chi phí theo giao thức đăng ký trước. Không dừng nghiên cứu tại bản preview này.
