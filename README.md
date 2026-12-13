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

## Cách AI hoạt động

```mermaid
flowchart LR
    A["Webcam"] --> B["MediaPipe HandLandmarker\n(21 khớp tay 3D)"]
    B --> C["107 đặc trưng hình học"]
    C --> D["HandPoseMLP\n(ONNX Runtime Web)"]
    D --> E["Bộ lọc ổn định & OOD Gate"]
    E --> F["Nhãn chữ cái VSL"]
```

Hệ thống theo dõi 21 khớp tay theo thời gian thực, kết hợp bộ lọc chống rung chuyển động, bỏ phiếu theo cửa sổ trượt và cổng lọc cử chỉ lạ (OOD Gate) để hạn chế nhận nhầm.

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
