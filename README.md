# GTSRB PartLight

Đồ án môn Học máy về nhận dạng 43 lớp biển báo giao thông trên GTSRB. Nhóm đối chiếu LAMDA, các cấu hình tăng cường dữ liệu và PartLight trên ảnh sạch, ảnh thay đổi ánh sáng và ảnh bị che khuất.

- [Notebook chạy benchmark](notebooks/benchmarks/) gồm bốn thí nghiệm từ ResNet-18 LAMDA đến ResNet-34 PartLight v3.1.
- [Kết quả và checkpoint](final_results/) gồm notebook có output, bảng số liệu, hình minh họa và trọng số. Các file `.pth` dùng Git LFS. Sau khi clone, chạy `git lfs pull` để tải trọng số nếu chúng chưa có trên máy.
- [Phân công](scripts/PHAN_CONG_NHOM.md) và [hỏi đáp bảo vệ](scripts/HOI_DAP_BAO_VE_GTSRB.md).

Xem [ghi chú notebook](notebooks/README.md) và [mô tả kết quả](final_results/README.md) để tìm file tương ứng với từng benchmark.
