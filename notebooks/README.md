# Danh Mục Notebooks Thực Nghiệm GTSRB (ResNet-18 & ResNet-34)

## Bản trình bày và chạy lại trên Kaggle

Mỗi notebook trong `benchmarks/` là một tệp độc lập. Các mục dùng chung thứ tự từ cấu hình, dữ liệu và mô hình đến huấn luyện, bảng kết quả và biểu đồ. Bản trình bày chưa có output. Các kết quả đã chạy nằm trong `kaggle/` của từng backbone.

| Notebook | Nội dung trình bày |
| --- | --- |
| [01 · Baseline ResNet-18](benchmarks/01-resnet18-lamda-baseline.ipynb) | Cross-entropy và LAMDA trên bốn kịch bản. Thí nghiệm ban đầu dùng tập test khi chọn checkpoint. |
| [02 · PartLight v3](benchmarks/02-resnet34-partlight-v3.ipynb) | So sánh LAMDA gốc, LAMDA + Aug mạnh và PartLight v3 trên ResNet-34. |
| [03 · Đối chứng augmentation](benchmarks/03-resnet34-augmentation.ipynb) | Đo ảnh hưởng của năm pipeline augmentation trên cùng kiến trúc LAMDA. |
| [04 · PartLight v3.1](benchmarks/04-resnet34-partlight-v31.ipynb) | Trình bày các thay đổi của v3.1 và so sánh với hai mô hình đối chứng. |

Import tệp `.ipynb` lên Kaggle, chọn GPU, bật Internet và chạy từ đầu đến cuối. Nếu muốn dùng chung checkpoint M1/M2 từ notebook 02 cho notebook 03 hoặc 04, gắn output qua **Add Input** rồi điền `REUSE_INPUT_DIR`. Sau khi chạy, mở **Đánh giá và xuất bảng kết quả** để xem bảng và CSV, rồi mở **Biểu đồ và minh họa** để trình bày các kịch bản và ví dụ dự đoán.

Cấu trúc thư mục được phân chia rõ ràng theo hai họ backbone chính: **ResNet-18** và **ResNet-34**. Trong mỗi họ backbone, các notebook được phân định thành:
- **`kaggle/`**: Chứa các notebook đã tải về từ Kaggle kèm đầy đủ kết quả thực thi (outputs, logs, đồ thị trực quan hóa).
- **`R&D/`**: Chứa các mã nguồn nghiên cứu & phát triển (bản thảo clean trước khi tải lên Kaggle).

---

## 1. Cấu Trúc Thư Mục

```
notebooks/
├── resnet18/
│   ├── kaggle/
│   │   ├── gtsrb.ipynb                  # Benchmark chuẩn tái hiện bài báo LAMDA (ResNet-18)
│   │   ├── lamdapartlight.ipynb          # Nghiên cứu mở rộng PartLight v1 (ResNet-18)
│   │   ├── lamdapartlightv2.ipynb        # Nghiên cứu mở rộng PartLight v2 (ResNet-18)
│   │   └── lamdapartlightv2-1.ipynb      # Nghiên cứu mở rộng PartLight v2.1 (ResNet-18)
│   └── R&D/
│       ├── gtsrb_lamda_partlight.ipynb       # Mã nguồn R&D PartLight v1
│       ├── gtsrb_lamda_partlight-v2.ipynb     # Mã nguồn R&D PartLight v2
│       └── gtsrb_lamda_partlight_v2_1.ipynb   # Mã nguồn R&D PartLight v2.1
│
└── resnet34/
    ├── kaggle/
    │   ├── gtsrb-resnet34-rigorous.ipynb        # Benchmark nghiêm ngặt chuẩn ResNet-34
    │   ├── gtsrb_resnet34_aug_benchmark.ipynb   # Benchmark đối chiếu tăng cường dữ liệu ResNet-34
    │   ├── gtsrb-resnet34-m3-v31.ipynb          # Benchmark LAMDA, LAMDA + augmentation và PartLight v3.1
    │   └── lamdapartlightv3.ipynb               # Nghiên cứu mở rộng PartLight v3 (ResNet-34)
    └── R&D/
        ├── gtsrb_resnet34_lamda_vs_partlight_v3.ipynb  # Mã nguồn R&D LAMDA vs PartLight v3
        └── gtsrb_resnet34_rigorous_benchmark.ipynb     # Mã nguồn R&D Rigorous Benchmark ResNet-34
```

---

## 2. Chi Tiết Các Notebook

### 🔹 ResNet-18
- **`resnet18/kaggle/gtsrb.ipynb`**:
  - Tái hiện 100% quy trình bài báo LAMDA trên ResNet-18.
  - Kết quả: Benign `99.53%` (+0.22 pp), Natural Light `78.65%` (+3.59 pp), Shadow `95.66%` (+2.59 pp), RP2 Patch `47.62%` (+13.02 pp).
- **`resnet18/kaggle/lamdapartlight.ipynb` & `lamdapartlightv2*.ipynb`**:
  - Các phiên bản nghiên cứu cấu trúc phân rã đặc trưng / xử lý ánh sáng tự nhiên (PartLight) trên nền tảng ResNet-18.

### 🔹 ResNet-34
- **`resnet34/kaggle/gtsrb-resnet34-rigorous.ipynb`**:
  - Benchmark ResNet-34 đánh giá toàn diện tính bền vững trước các tấn công vật lý theo chuẩn kiểm thử nghiêm ngặt.
- **`resnet34/kaggle/gtsrb_resnet34_aug_benchmark.ipynb`**:
  - So sánh năm cấu hình tăng cường dữ liệu trên ResNet-34. Bản tải từ Kaggle có kết quả trên bảy kịch bản kiểm thử. [Kaggle, phiên bản 1](https://www.kaggle.com/code/vanton2005/gtsrb-resnet34-aug)
- **`resnet34/kaggle/gtsrb-resnet34-m3-v31.ipynb`**:
  - So sánh PartLight v3.1 với LAMDA gốc và LAMDA dùng tăng cường dữ liệu mạnh. Bản tải từ Kaggle có kết quả trên bảy kịch bản kiểm thử. [Kaggle, phiên bản 3](https://www.kaggle.com/code/vanton2005/gtsrb-resnet34-m3-v31)
- **`resnet34/kaggle/lamdapartlightv3.ipynb`**:
  - Phiên bản PartLight v3 nâng cấp mở rộng trên backbone ResNet-34.
