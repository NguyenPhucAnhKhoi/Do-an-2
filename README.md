# signtype. — Luyện Ngôn Ngữ Ký Hiệu Tiếng Việt (VSL 22)

> Ứng dụng web học và thực hành **22 chữ cái Ngôn ngữ Ký hiệu Tiếng Việt không dấu** theo thời gian thực qua webcam. Mô hình AI chạy trực tiếp ngay trên trình duyệt — không cần cài đặt nặng, phản hồi tức thì ở ~30 FPS.

![VSL 22](https://img.shields.io/badge/VSL-22%20ch%E1%BB%AF%20c%C3%A1i-22e58b?style=flat-square)
![MediaPipe](https://img.shields.io/badge/Hand%20Tracking-MediaPipe-0ea5e9?style=flat-square)
![ONNX Runtime Web](https://img.shields.io/badge/Inference-ONNX%20Runtime%20Web-7c3aed?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-f5a524?style=flat-square)

---

## Bắt đầu nhanh (chỉ 2 bước)

Để chạy bản Web App, máy bạn chỉ cần cài sẵn **Python 3.10+** (không cần cài thêm thư viện ngoài):

```bash
# 1. Tải dự án về máy
git clone https://github.com/NguyenPhucAnhKhoi/Do-an-2.git
cd Do-an-2

# 2. Khởi chạy web local
python serve.py
```

Trình duyệt sẽ tự động mở tại **`http://127.0.0.1:8000/study`** (có thể đổi cổng bằng `python serve.py --port 8080`).  
Bấm nút **Bật Webcam** trên màn hình để hệ thống tự nạp AI và bắt đầu luyện tập.

---

## Các tính năng chính

| Trang | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| **Học tập** | `/study` | Gồm 3 giai đoạn liền mạch cho từng bài: **Hướng dẫn** → **Luyện tập** → **Kiểm tra** |
| **Giáo trình 12 bài** | `/roadmap` | Lộ trình 4 chặng học tăng dần (mỗi bài chỉ 2–3 chữ mới), theo dõi tiến độ hoàn thành |
| **Đánh vần tên** | `/speller` | Nhập tên hoặc câu tiếng Việt bất kỳ, xem hoạt ảnh từng chữ và luyện trực tiếp với webcam |

### Ba mức độ bài kiểm tra
Trước khi bắt đầu mỗi bài kiểm tra, bạn có thể chọn mức độ phù hợp (đồng hồ chỉ chạy sau khi bấm **Bắt đầu kiểm tra**):

| Mức độ | Đề & Thời gian | Gợi ý hỗ trợ | Điều kiện qua bài |
| :--- | :--- | :--- | :--- |
| **Dễ** | Đề rút gọn · Thời gian rộng rãi (`1.6x`) | Hiện đầy đủ ảnh mẫu & 5 ngón tay | Chính xác `≥ 70%` · Tối đa `3` lần bỏ qua |
| **Trung bình** | Đủ đề · Thời gian vừa phải (`1.15x`) | Ẩn ảnh mẫu, giữ gợi ý 5 ngón tay | Chính xác `≥ 80%` · Tối đa `2` lần bỏ qua |
| **Khó** | Đủ đề · Tốc độ cao (`0.85x`) | Ẩn toàn bộ gợi ý | Chính xác `≥ 90%` · Không bỏ qua (`0`) |

### 22 chữ cái hỗ trợ
`A, B, C, D, E, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, X, Y` *(không bao gồm F, J, W, Z và dấu thanh)*.

---

## Cách AI nhận diện hoạt động

```mermaid
flowchart LR
    A["Webcam (30 FPS)"] --> B["MediaPipe HandLandmarker\n(21 khớp tay 3D)"]
    B --> C["Trích xuất 107 đặc trưng\n(tọa độ + góc khớp + tỷ lệ 2D)"]
    C --> D["HandPoseMLP\n(ONNX Runtime Web)"]
    D --> E["Bộ lọc ổn định & OOD Gate\n(loại ký hiệu lạ / chuyển động mờ)"]
    E --> F["Kết quả chữ cái VSL"]
```

- **Chống nhiễu & chống nhảy nhãn:** Dùng bộ làm mượt tọa độ theo vận tốc, bỏ qua khung hình khi tay đang di chuyển nhanh và bỏ phiếu trượt (`≥ 4/7` khung hình ổn định).
- **Lọc ký hiệu lạ (OOD Gate):** Đo khoảng cách tới các cụm mẫu (`ood_prototypes.json`) để từ chối các cử chỉ không nằm trong 22 chữ VSL.

---

## Cấu trúc thư mục

```text
Do-an-2/
├── serve.py              # Chạy web server local (hỗ trợ /study, /roadmap, /speller)
├── retrain.bat           # Script chạy nhanh pipeline huấn luyện lại trên Windows
├── requirements.txt      # Danh sách thư viện Python cho phần huấn luyện & Desktop
│
├── web/                  # Mã nguồn giao diện Web App
│   ├── index.html        # Cấu trúc các màn hình
│   ├── theme.css         # Bảng màu chủ đạo tập trung (đổi màu toàn web tại đây)
│   ├── styles.css        # Giao diện Tối / Sáng & hiệu ứng chuyển cảnh
│   ├── app.js            # Logic học tập, kiểm tra, đánh vần tên & điều hướng URL
│   ├── ai-engine.js      # Bộ suy luận MediaPipe + ONNX chạy trực tiếp trên trình duyệt
│   └── curriculum.js     # Dữ liệu 22 chữ cái và giáo trình 4 chặng · 12 bài
│
├── models/               # Toàn bộ file mô hình đã xuất (dùng chung cho Web & Desktop)
│   ├── hand_landmarker.task
│   ├── sign_classifier.onnx
│   ├── labels.json
│   ├── ood_prototypes.json
│   └── ood_prototypes.npz
│
├── ml/                   # Pipeline Python xử lý dữ liệu, huấn luyện & chạy Desktop
│   ├── features.py       # Hàm trích xuất 107 đặc trưng & augmentation 3D
│   ├── vsl_poses.py      # Bộ tạo dáng tay 3D dự phòng
│   ├── 0_build_synthetic_dataset.py
│   ├── 1_collect.py      # Thu thập thêm mẫu thật qua webcam
│   ├── 2_train_export.py # Train PyTorch MLP & xuất ONNX + OOD
│   └── 3_realtime_infer.py # Chạy nhận diện trực tiếp bằng cửa sổ OpenCV
│
├── data/                 # Dataset đặc trưng đã trích xuất (hand_dataset.npz)
└── assets/               # Ảnh mẫu 22 dáng tay (pose_sample/) & ảnh huấn luyện
```

---

## Tùy chỉnh màu sắc giao diện

Mọi màu nhấn chính của website (logo, thanh tab, nút bấm, ngón tay nổi bật và khung xương AI trên webcam) đều được quản lý tập trung trong **`web/theme.css`**.

- Đổi trực tiếp 2 mã màu `--brand-dark` / `--brand-light` ở đầu file `web/theme.css`, **hoặc**
- Thêm thuộc tính `data-accent="..."` vào thẻ `<html>` với 5 bộ màu có sẵn: `emerald` · `sky` · `violet` · `amber` · `rose`.

---

## Dành cho phát triển & huấn luyện lại mô hình

Chỉ cần cài các thư viện Python khi bạn muốn thu thập thêm dữ liệu, retrain mô hình hoặc chạy bản OpenCV trên desktop:

```bash
pip install -r requirements.txt
```

- **Huấn luyện lại toàn bộ mô hình (tự tạo dataset + train + xuất ra `models/`):**
  ```bash
  # Cách nhanh trên Windows
  retrain.bat

  # Hoặc chạy từng bước
  python ml/0_build_synthetic_dataset.py
  python ml/2_train_export.py
  ```
- **Thu thập thêm dữ liệu bằng webcam cá nhân:**
  ```bash
  python ml/1_collect.py
  ```
- **Chạy nhận diện trực tiếp bằng cửa sổ OpenCV (Desktop):**
  ```bash
  python ml/3_realtime_infer.py
  ```
