# signtype. — Luyện Ngôn Ngữ Ký Hiệu Tiếng Việt (VSL 22)

> Ứng dụng web học và thực hành **22 chữ cái Ngôn ngữ Ký hiệu Tiếng Việt không dấu** theo thời gian thực qua webcam. Mô hình AI chạy trực tiếp ngay trên trình duyệt — không cần cài đặt nặng, phản hồi tức thì ở ~30 FPS.

![VSL 22](https://img.shields.io/badge/VSL-22%20ch%E1%BB%AF%20c%C3%A1i-22e58b?style=flat-square)
![MediaPipe](https://img.shields.io/badge/Hand%20Tracking-MediaPipe-0ea5e9?style=flat-square)
![ONNX Runtime Web](https://img.shields.io/badge/Inference-ONNX%20Runtime%20Web-7c3aed?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-f5a524?style=flat-square)

---

## Tính năng nổi bật

- **Học tập 3 giai đoạn (`/study`):** Mỗi bài đi từ **Hướng dẫn từng chữ** (ảnh mẫu, 3 bước đặt tay, trạng thái 5 ngón + thử trực tiếp trước webcam) → **Luyện tập** theo nhịp gõ → **Kiểm tra** tính giờ.
- **Giáo trình 4 Chặng · 12 Bài (`/roadmap`):** Lộ trình tăng dần từ dễ đến khó (mỗi bài chỉ 2–3 chữ mới), tự động lưu tiến độ và thứ hạng từng bài.
- **3 mức độ kiểm tra (Dễ / Trung bình / Khó):** Cho phép chọn độ khó trước khi bắt đầu đếm ngược, phù hợp từ người mới làm quen đến thử thách thực chiến ẩn toàn bộ gợi ý.
- **Đánh vần tên cá nhân hóa (`/speller`):** Nhập tên hoặc câu tiếng Việt bất kỳ, xem trình diễn hoạt ảnh từng dáng tay theo nhịp và luyện trực tiếp với webcam ngay tại chỗ.
- **Hỗ trợ 22 chữ cái VSL không dấu:** `A, B, C, D, E, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, X, Y`.

---

## Trải nghiệm trên Website

- **Học trực quan, từng bước một:** Người mới bắt đầu chỉ cần mở webcam, nhìn ảnh mẫu và sơ đồ 5 ngón tay để làm theo; hệ thống sẽ tự xác nhận ngay khi bạn giơ đúng dáng.
- **Luyện tập theo nhịp gõ hiện đại:** Mô phỏng trải nghiệm luyện gõ nhanh với chỉ số tốc độ (ký hiệu/phút), độ chính xác, chuỗi combo và gợi ý ôn lại những chữ hay nhầm.
- **Kiểm tra linh hoạt theo trình độ:** Chọn mức **Dễ**, **Trung bình** hoặc **Khó** trước khi bấm bắt đầu, phù hợp cả khi mới tập lẫn khi muốn thử thách phản xạ không cần gợi ý.
- **Giao diện gọn gàng, hỗ trợ Tối / Sáng:** Chuyển đổi mượt mà giữa các mục **Học tập**, **Giáo trình 12 bài** và **Đánh vần tên**, lưu tiến độ học tự động trên trình duyệt.

---

## Hướng dẫn chạy

### Chạy Web App (chỉ cần Python 3.10+)

```bash
git clone https://github.com/NguyenPhucAnhKhoi/Do-an-2.git
cd Do-an-2
python serve.py
```

Trình duyệt sẽ mở tại **`http://127.0.0.1:8000/study`** (hoặc đổi cổng bằng `python serve.py --port 8080`). Bấm **Bật Webcam** để bắt đầu.

### Chạy bản Desktop / Huấn luyện lại mô hình (tùy chọn)

```bash
pip install -r requirements.txt

# Chạy nhận diện trực tiếp bằng cửa sổ OpenCV
python ml/3_realtime_infer.py

# Hoặc huấn luyện lại mô hình trên Windows
retrain.bat
```
