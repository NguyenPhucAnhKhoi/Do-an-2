# signtype. — Luyện Ngôn Ngữ Ký Hiệu Tiếng Việt (VSL 22)

Ứng dụng web học và luyện tập **22 chữ cái Ngôn ngữ Ký hiệu Tiếng Việt không dấu** theo thời gian thực trực tiếp trên trình duyệt, sử dụng **MediaPipe HandLandmarker** + **HandPoseMLP (ONNX Runtime Web)** + **OOD Multi-Prototype Gate**.

## Tính năng chính
- **Giáo trình 4 Chặng · 12 Bài học** (`/roadmap`): Lộ trình tăng dần từ 2–3 chữ mới mỗi bài, mỗi bài gồm 3 giai đoạn:
  1. **Hướng dẫn** (`/study/lesson-XX/guide`): Ảnh mẫu, 3 bước đặt tay, trạng thái 5 ngón và webcam kiểm tra trực tiếp.
  2. **Luyện tập** (`/study/lesson-XX/practice`): Gõ ký hiệu theo nhịp chữ kiểu Monkeytype kèm tốc độ (SPM), độ chính xác, combo.
  3. **Kiểm tra** (`/study/lesson-XX/exam`): 3 mức độ **Dễ / Trung bình / Khó** với thời gian, gợi ý và yêu cầu đạt riêng.
- **Đánh vần tên cá nhân hóa** (`/speller`): Nhập tên hoặc câu tiếng Việt bất kỳ, tự bỏ dấu, trình diễn hoạt ảnh theo nhịp và luyện ngay với webcam tại chỗ.
- **Nhận diện AI chạy 100% trên trình duyệt**: Không cần backend suy luận, vẽ khung xương 21 khớp tay mượt mà ở 30 FPS.
- **Tùy biến giao diện tập trung**: Chuyển Tối/Sáng và đổi tone màu chủ đạo toàn web chỉ trong 1 file `web/theme.css`.

## Cấu trúc thư mục

```text
.
├── serve.py                 # Server local chạy web app (SPA routes: /study, /roadmap, /speller)
├── retrain.bat              # Script tự động build dataset & retrain model trên Windows
├── requirements.txt         # Thư viện Python cho pipeline training & desktop inference
├── models/                  # Toàn bộ trọng số & artifacts phục vụ suy luận (Web + Desktop)
│   ├── hand_landmarker.task # MediaPipe HandLandmarker
│   ├── sign_classifier.onnx # Mô hình phân loại 22 chữ VSL + UNKNOWN
│   ├── labels.json          # Danh sách nhãn lớp
│   ├── ood_prototypes.json  # Tâm cụm OOD cho trình duyệt
│   └── ood_prototypes.npz   # Tâm cụm OOD cho Python
├── data/                    # Dataset đặc trưng 107 chiều đã trích xuất
│   └── hand_dataset.npz
├── ml/                      # Pipeline huấn luyện & suy luận Python
│   ├── features.py          # Trích xuất 107 đặc trưng & augmentation 3D/occlusion
│   ├── vsl_poses.py         # Bộ sinh dáng tay động học 3D dự phòng
│   ├── 0_build_synthetic_dataset.py
│   ├── 1_collect.py         # Thu thập mẫu trực tiếp từ webcam
│   ├── 2_train_export.py    # Huấn luyện PyTorch MLP & xuất ONNX + OOD
│   └── 3_realtime_infer.py  # Nhận diện thời gian thực bằng OpenCV (Desktop)
├── web/                     # Giao diện Web App (HTML / CSS / ES Modules)
│   ├── index.html
│   ├── theme.css            # Cấu hình màu chủ đạo tập trung
│   ├── styles.css
│   ├── app.js
│   ├── ai-engine.js
│   └── curriculum.js
├── assets/                  # Ảnh mẫu 22 dáng tay (pose_sample/) & ảnh tổng hợp (synthetic/)
└── docs/                    # Tài liệu dự án & yêu cầu đề bài
```

## Chạy nhanh Web App

Yêu cầu: Python 3.10+ (không cần cài thêm thư viện ngoài để chạy web).

```bash
python serve.py
```

Hoặc chỉ định cổng khác:

```bash
python serve.py --port 8080
```

Trình duyệt sẽ mở tại `http://127.0.0.1:8000/study` (hoặc cổng bạn chọn). Bấm **Bật Webcam** để bắt đầu nhận diện trực tiếp.

## Huấn luyện lại mô hình (Retrain) & Chạy bản Desktop

Cài đặt thư viện Python:

```bash
pip install -r requirements.txt
```

Chạy pipeline build dataset + train + xuất ONNX & OOD prototypes:

```bash
# Windows (nhanh)
retrain.bat

# Hoặc chạy từng bước thủ công
python ml/0_build_synthetic_dataset.py
python ml/2_train_export.py
```

Chạy nhận diện bằng cửa sổ OpenCV (Desktop):

```bash
python ml/3_realtime_infer.py
```
