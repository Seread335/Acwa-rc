# ACWA-Sense 0.4 — bản nghiên cứu để mời đánh giá

**Đây là gì?** Model Omni nhận trực tiếp hình ảnh và âm thanh. ACWA là mạng học được cách sắp xếp và truy xuất bộ nhớ giác quan. Bản joint có 40.771 tham số học thật mỗi seed, ba seed chạy cùng nhau để ổn định kết quả; bộ nền Qwen 4,703 tỷ tham số không bị thay đổi. Đây chưa phải model AI độc lập hay AGI.

**Dùng thử:** chạy trên Linux, hoặc thử WSL2 nếu sử dụng Windows (WSL2 chưa kiểm chứng). Tải ~10 GB trọng số Qwen chính thức, cần khoảng 12 GB RAM và 18 GB dung lượng đĩa. Xem các bước trong README.md. Chọn video thật dài 7–23 giây có âm thanh, lưu bộ nhớ, truy tìm đoạn sự kiện theo danh sách 45 nhãn. Có chế độ so sánh câu hỏi 3 lựa chọn của ACWA, đối chứng chỉ đọc câu hỏi và Omni gốc. Không gửi dữ liệu lên máy chủ.

**Kết quả:** 80 clip thật gồm 48 huấn luyện, 16 phát triển, 16 kiểm tra khóa trước; 40.880 khung hình giải mã, 77.749 token giác quan; 308 câu hỏi thật. Tập kiểm tra khóa trước: tìm đúng đoạn 46/74 (62,2%), ngang đối chứng theo thời điểm trung bình; hỏi đáp đúng 37/63, Omni gốc 36/63, đối chứng chỉ đọc câu hỏi 39/63. Chưa chứng minh vượt đối chứng mạnh nhất. Xem RESULTS.md để đọc toàn bộ kiểm tra, chi phí và giới hạn.

**Giấy phép:** Qwen Research License cho nghiên cứu phi thương mại. Bản này không chứa video gốc, câu hỏi/đáp án nguồn, bộ nhớ riêng hay trọng số Qwen; chỉ mã, trọng số ACWA đã học, thông báo bản quyền và nguồn tải chính thức. Chủ dự án phải duyệt trước khi công khai. Mời đánh giá, không tuyên bố model đã mạnh hơn Omni hay hiểu không gian 3D.
