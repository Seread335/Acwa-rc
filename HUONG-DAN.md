# Chạy thử ACWA RC16
Bản GitHub là mã nguồn và trọng số thật đã kiểm tra, không chứa dữ liệu ghi âm/ảnh, dữ liệu dẫn xuất của bản demo riêng tư hay nhật ký nội bộ. Bạn có thể chạy trên máy tính bằng Python 3.12 x64.

1. Tải repo bằng Code → Download ZIP hoặc git clone https://github.com/Seread335/Acwa-rc.git.
2. Mở terminal tại thư mục repo; `python -m pip install -e .`.
3. Kiểm tra file trọng số: `python tools/verify_release.py` (số tham số học lưu trong bốn file là 10.339; không phải một model kết nối duy nhất).
4. Chuẩn bị dữ liệu thật: tệp WAV stereo PCM signed16 24 kHz hoặc nguồn stereo đã hiệu chuẩn. Không tự dựng dữ liệu kiểm chứng.
5. Chạy `python -m acwa_world audio-events --wav path/to/real.wav --out audio_result --mode temporal --stream`. Mở kết quả trong thư mục output. Xem `python -m acwa_world --help` để biết các chế độ khác.

**Lưu ý:** model âm thanh dự đoán xác suất onset/activity, không nhận dạng lời nói hay phân loại toàn bộ âm thanh. Stereo cần cặp camera đã hiệu chuẩn và pose phù hợp; Aria cần VRS và pose có cùng đồng hồ. Đọc README và MODEL-CARD trước khi đánh giá. Trình xem riêng tư người dùng đã nhận là phát lại kết quả đã tính, không phải inference trên Android. Bản public không chứa nguồn dữ liệu mẫu, vì vậy không mang theo launcher một chạm của bản riêng tư.
