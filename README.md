# Finger Frame Camera

Dự án Finger Frame Camera là một ứng dụng Computer Vision (sử dụng MediaPipe và OpenCV), giúp tạo ra một hiệu ứng cắt khung hình ảnh (Frame Lock) sống động tức thời phụ thuộc vào tọa độ các ngón tay của bạn.

Ngay khi bạn xòe tay ra đa giác (từ 3 điểm ngón tay trở lên), thuật toán sẽ nhận diện, ổn định góc (Smoothing) và đóng băng khung hình (freeze background) nếu giữ đủ lâu. Vị trí theo phần tay đa giác đó sẽ cắt cảnh đang có mặt ở webcam để lồng lên bức ảnh cố định tạo nên hiệu ứng không gian đẹp mắt.

## Yêu cầu môi trường

- Hệ điều hành: Windows / macOS / Linux
- Python: 3.9 trở lên
- Có kết nối tới một Webcam

## Hướng dẫn Cài Đặt

1. **Clone hoặc tải dự án** về máy tính và mở terminal/cmd truy cập vào thư mục của project.
2. **Cài đặt các gói phụ thuộc** (Khuyên dùng môi trường ảo `venv`):
   ```bash
   pip install -r requirements.txt
   ```

## Hướng dẫn Chạy Chương Trình

Chạy tập lệnh sinh ra điểm vào chính `main.py`:

```bash
python main.py
```

## Cách Sử Dụng & Trải nghiệm

1. **Chế độ chờ (Waiting):** Sau khi camera bật lên, hãy giơ một hoặc cả hai tay vào màn hình camera.
2. **Nhận diện (Detecting & Stabilizing):**
   - Hãy xòe các ngón tay bạn muốn tạo thành các điểm trên "Khung".
   - Sẽ có các chấm tròn bọc trên đầu các ngón tay đang duỗi. Hãy giữ tay bạn **đứng im** ở trong khung hình đó. 
   - Một thanh tiến trình chạy (Progress Bar) phần trăm % sẽ được hiện lên.
3. **Đóng băng khung (Frame Locked):** 
   - Khi tiến trình đạt 100%, background sẽ bị đóng băng. Đa giác ngón tay của bạn đã trở thành một chiếc cửa sổ Camera Live hiển thị khung hình tiếp tục bên ngoài màn hình đứng im.
   - Các hiệu ứng lấp lánh (Sparkle) và viên thuốc UI (Pill label) sẽ hiển thị nổi bật.
4. **Bỏ đóng băng / Mở lại (Reset):**
   - Đơn giản chỉ cần thả tay xuống khỏi camera trong vài giây / Hoặc ấn phím `r` theo cách thủ công. Mọi thứ sẽ về lại bước 1.

## Các phím điều khiển (bấm trên màn hình chiếu trực tiếp)

- Bấm `q` : Tắt hoàn toàn chương trình.
- Bấm `r` : Bỏ thao tác khóa / Load lại trạng thái đo tay.
