# CNN Mangosteen Classifier (Phân loại độ chín Măng cụt)

Dự án ứng dụng Mạng nơ-ron tích chập (CNN) để tự động nhận diện và phân loại độ chín của măng cụt trực tiếp từ hình ảnh thô, phục vụ tự động hóa chuỗi cung ứng và logistics nông sản.

**Sinh viên thực hiện:** Lê Minh Triết (B2308335)  
**Chuyên ngành:** Kỹ thuật Máy tính - Trường Đại học Cần Thơ (CTU)  
**Học phần:** Mạng nơ-ron nhân tạo (CT384)

## Thông số Kỹ thuật & Hiệu suất
- **Môi trường phát triển:** MATLAB (Được tối ưu hóa chạy tốt trên môi trường tính toán cục bộ và Windows Subsystem for Linux - WSL2).
- **Phần cứng huấn luyện:** NVIDIA GeForce RTX 3050 Laptop GPU. Mạng sử dụng thiết lập `'ExecutionEnvironment', 'gpu'` để tăng tốc xử lý.
- **Cấu trúc mạng:** CNN 4 khối tích chập liên tiếp (Conv -> BatchNorm -> ReLU -> MaxPool).
- **Thuật toán tối ưu:** SGDM (Initial Learn Rate: 0.01, Max Epochs: 20, MiniBatchSize: 64).
- **Độ chính xác (Global Accuracy):** Đạt **92.00%** trên tập dữ liệu kiểm thử độc lập (Test set).

## 🛠 Hướng dẫn sử dụng Mã nguồn

Mã nguồn được chia thành 2 script chính, được đặt trong thư mục `/src/`:

### 1. Huấn luyện mô hình (`train_cnn.m`)
File này thực thi toàn bộ quy trình từ xử lý ảnh đầu vào, xây dựng mạng, huấn luyện trên GPU và trích xuất đặc trưng:
- Tự động chuẩn hóa kích thước ảnh về `224x224x3` và phân chia tập dữ liệu theo tỷ lệ 70% Train, 15% Validation, 15% Test.
- Xuất biểu đồ lịch sử huấn luyện (Loss/Accuracy) và Ma trận nhầm lẫn (Confusion Matrix).
- Tính toán Phân tích Thành phần Chính (PCA) để trực quan hóa không gian đặc trưng 3D của mạng lưới.
- Lưu trọng số mạng hoàn chỉnh ra file `.mat`.

### 2. Kiểm thử mô hình hàng loạt (`evaluate_model.m`)
Script phục vụ quá trình Inference để đánh giá mô hình trên dữ liệu mới:
- Quét toàn bộ ảnh trong thư mục chỉ định và tự động ánh xạ nhãn thực tế từ tên file bằng Regex.
- Đưa qua mô hình phân loại và kết xuất Ma trận nhầm lẫn đánh giá tổng thể.