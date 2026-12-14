# signtype. — Luyện Ngôn Ngữ Ký Hiệu Tiếng Việt (VSL 22)

> Ứng dụng web học, luyện tập và phiên dịch **22 chữ cái Ngôn ngữ Ký hiệu Tiếng Việt không dấu** theo thời gian thực qua webcam. Toàn bộ mô hình AI chạy trực tiếp ngay trên trình duyệt — không cần gửi video lên server, phản hồi tức thì ở ~30–60 FPS.

![VSL 22](https://img.shields.io/badge/VSL-22%20ch%E1%BB%AF%20c%C3%A1i-22e58b?style=flat-square)
![MediaPipe](https://img.shields.io/badge/Hand%20Tracking-MediaPipe-0ea5e9?style=flat-square)
![ONNX Runtime Web](https://img.shields.io/badge/Inference-ONNX%20Runtime%20Web-7c3aed?style=flat-square)
![PyTorch](https://img.shields.io/badge/Training-PyTorch%20MLP-ee4c2c?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-f5a524?style=flat-square)

---

## Tính năng nổi bật

- **Học tập 3 giai đoạn (`/study`):** Mỗi bài đi từ **Hướng dẫn từng chữ** (ảnh mẫu, 3 bước đặt tay, trạng thái 5 ngón + thử trực tiếp trước webcam) → **Luyện tập** theo nhịp gõ → **Kiểm tra** tính giờ với 3 mức độ (**Dễ / Trung bình / Khó**).
- **Giáo trình 4 Chặng · 12 Bài (`/roadmap`):** Lộ trình tăng dần từ dễ đến khó (mỗi bài 2–3 chữ mới), tự động lưu tiến độ và thứ hạng từng bài trên trình duyệt.
- **Đánh vần tên cá nhân hóa (`/speller`):** Nhập tên hoặc câu tiếng Việt bất kỳ, xem trình diễn từng dáng tay theo nhịp và thực hành trực tiếp cùng webcam.
- **Phiên dịch AI tự do (`/live`):** Giơ bất kỳ chữ cái nào trong 22 chữ VSL để AI nhận diện trực tiếp, hiển thị Top 3 xác suất và tự động ghép thành văn bản.
- **Chứng nhận tốt nghiệp (`/certificate`):** Mở khóa sau khi hoàn thành đủ 12/12 bài, cho phép nhập & khóa tên cố định để xuất ảnh Certificate độ phân giải cao (`.PNG`).
- **Hỗ trợ 22 chữ cái VSL không dấu:** `A, B, C, D, E, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, X, Y`.

---

## Mô hình AI & Kiến trúc nhận diện

Hệ thống chạy pipeline nhận diện **4 bước khép kín hoàn toàn trên trình duyệt** (100% client-side, dùng chung kiến trúc 1:1 với bản Python desktop):

```text
Webcam Frame ─▶ MediaPipe HandLandmarker (21 khớp 3D)
             ─▶ Trích xuất đặc trưng Palm-Canonical 3D (116 chiều)
             ─▶ HandPoseMLP / ONNX Runtime Web (23 lớp: 22 chữ VSL + UNKNOWN)
             ─▶ Cổng lọc ngoài tập Multi-Prototype OOD + Bỏ phiếu khung trượt
```

| Thành phần | Mô hình / Thuật toán | Vai trò & Thông số chính |
| :--- | :--- | :--- |
| **Theo dõi bàn tay** | **MediaPipe HandLandmarker** (`hand_landmarker.task` · ~7.6 MB) | Phát hiện và bám sát **21 điểm khớp bàn tay 3D** theo thời gian thực qua WebGPU/WASM, kèm bộ lọc làm mượt chuyển động thích ứng vận tốc. |
| **Đặc trưng hình học 3D** | **Palm-Canonical SO(3) Feature Extractor** (116 chiều) | Chuẩn hóa 21 khớp tay vào hệ trục trực chuẩn lòng bàn tay: **111 đặc trưng hình dạng** bất biến góc xoay 3D (tọa độ chuẩn hóa, 14 góc gập khớp, tỉ lệ duỗi/co từng ngón, khoảng cách giữa các đầu ngón) + **5 đặc trưng định hướng cổ tay**. Hỗ trợ đối xứng cả tay trái và tay phải. |
| **Phân loại ký hiệu** | **HandPoseMLP** (`sign_classifier.onnx` · ~136 KB) | Mạng nơ-ron đa tầng gọn nhẹ (`116 → 160 → 80 → 23` lớp, gồm BatchNorm + ReLU + Dropout), huấn luyện bằng **PyTorch** trên **9.120 mẫu 3D** (kết hợp tăng cường xoay 3D, lật gương và biến thiên khớp ngón), xuất sang **ONNX (opset 17)** và suy luận bằng **ONNX Runtime Web**. |
| **Chống nhận nhầm (OOD)** | **Multi-Prototype OOD Gate** (`ood_prototypes.json` · ~178 KB) | Phân cụm **K-Means (8 cụm/lớp)** trên không gian hình dạng bất biến 3D để kiểm tra sai lệch toàn bàn tay lẫn từng ngón riêng lẻ, kết hợp bỏ phiếu đa số trên cửa sổ trượt (5 khung hình) nhằm tự động từ chối dáng tay sai hoặc ngoài bộ 22 chữ VSL. |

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
