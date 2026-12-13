# Tăng cường dữ liệu cho LAMDA ResNet-34 trên GTSRB

Benchmark này khảo sát **năm cách tăng cường dữ liệu A0–A4** trong quá trình huấn luyện mô hình phân loại biển báo GTSRB. Cả năm cấu hình giữ kiến trúc ResNet-34 và các thành phần loss của LAMDA. Mục tiêu là xác định phép biến đổi ảnh nào giúp cải thiện khả năng nhận dạng dưới nhiễu ánh sáng, che khuất và cắt ảnh, đồng thời theo dõi độ chính xác trên ảnh sạch. Các số liệu trong tài liệu lấy từ benchmark augmentation của đồ án. [Notebook đã chạy](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) · [Bảng kết quả CSV](../final_results/03-resnet34-augmentation/results/aug_benchmark_summary.csv)

## 1. Tăng cường dữ liệu được dùng ở đâu?

Tăng cường dữ liệu tạo ra các phiên bản biến đổi của ảnh huấn luyện, chẳng hạn xoay nhẹ, đổi ánh sáng hoặc che một vùng ảnh. Ảnh biến đổi giữ nhãn của ảnh gốc. Trên GTSRB, mục đích là giúp mô hình học thêm các dấu hiệu còn nhận ra được khi biển báo xuất hiện trong điều kiện khó. Các pipeline A0–A4 tạo biến đổi ngẫu nhiên khi nạp mẫu train. Ảnh được resize về 224 × 224 và chuẩn hóa theo kênh RGB. Tập test dùng chung tiền xử lý xác định và cùng bộ bảy kịch bản đánh giá cho mọi cấu hình. [Mã pipeline và đánh giá trong notebook](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb)

### Thiết lập đối chứng

- **Dữ liệu.** Tập huấn luyện gồm 22.530 ảnh, tập validation gồm 4.110 ảnh và tập test gồm 12.630 ảnh. Train và validation được chia theo nhóm ảnh của cùng một biển báo (*track*) để các khung hình của một biển báo nằm trong cùng một tập.
- **Mô hình.** LAMDA ResNet-34 với cùng cấu hình backbone, adapter, head và loss. Các lần huấn luyện chạy 20 epoch với batch size 64. A0 và A4 dùng lại hai checkpoint LAMDA gốc và LAMDA + augmentation mạnh, tương ứng với M1 và M2 trong benchmark ResNet-34.
- **Chọn checkpoint.** A0 chọn theo Top-1 trên validation sạch. A1–A4 chọn bằng điểm tổng hợp gồm **40% ảnh sạch, 30% nhiễu ánh sáng và 30% che khuất 40%**. Hai chỉ số robustness trong điểm tổng hợp được tính trên tập con validation 1.500 ảnh. Tập test được dùng sau khi chốt checkpoint.
- **Chỉ số chính.** Top-1 accuracy là tỷ lệ ảnh có lớp dự đoán đầu tiên trùng với nhãn thật. Cột trung bình là trung bình cộng Top-1 của bảy kịch bản, với trọng số bằng nhau.

[Notebook augmentation](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) · [Nguồn checkpoint M1/M2](../final_results/02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb)

## 2. Năm cấu hình augmentation

| Cấu hình | Các phép biến đổi chính | Mục đích |
|---|---|---|
| **A0 · Augmentation nhẹ** | Xoay ngẫu nhiên trong khoảng ±10° và `ColorJitter` nhẹ cho độ sáng, độ tương phản và độ bão hòa. | Làm mốc đối chứng với các biến đổi phổ thông mà vẫn giữ được phần lớn nội dung ảnh. |
| **A1 · Augmentation tổng quát** | `TrivialAugmentWide` chọn ngẫu nhiên một phép biến đổi và độ mạnh. Sau khi đổi ảnh thành tensor, `RandomErasing` có xác suất 50% và chọn vùng xóa có diện tích mục tiêu 5–35% ảnh, điền giá trị ngẫu nhiên. | Tăng đa dạng ảnh bằng các phép có sẵn trong TorchVision và tập mô hình dự đoán khi thiếu một vùng ảnh. |
| **A2 · Tăng cường ánh sáng** | Xoay ±15°, `ColorJitter` mạnh hơn A0, sau đó áp dụng `DiverseLightAugV3` với xác suất 45%. | Mô phỏng thay đổi độ sáng toàn ảnh, sáng hoặc tối theo hướng và vệt chói cục bộ. |
| **A3 · Che khuất và cắt ảnh** | `RandomResizedCrop` với xác suất 35% và khoảng diện tích crop 45–100%, xoay ±15°, `ColorJitter` nhẹ và `MultiStyleOcclusion` với xác suất 50%. | Tập mô hình nhận dạng từ phần biển báo còn trong khung hoặc còn nhìn thấy. |
| **A4 · Kết hợp ánh sáng và che khuất** | Dùng nhánh crop của A3, `ColorJitter` mạnh như A2, rồi áp dụng hai nhánh ánh sáng và che khuất lần lượt với xác suất 45% và 50%. | Bao phủ cả biến đổi quang học và mất thông tin không gian trong một pipeline. Một ảnh có thể nhận cả hai phép. |

[Cấu hình A0–A4 trong notebook](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) · [TrivialAugmentWide](https://docs.pytorch.org/vision/main/generated/torchvision.transforms.TrivialAugmentWide.html) · [RandomErasing](https://docs.pytorch.org/vision/main/generated/torchvision.transforms.RandomErasing.html)

**Hai phép biến đổi chuyên biệt.** `DiverseLightAugV3` chọn giữa hiệu chỉnh gamma, gradient sáng/tối và vệt chói cục bộ. `MultiStyleOcclusion` chọn giữa che hình chữ nhật bằng một mức sáng cố định, che từ một cạnh ảnh, hoặc thay một vùng bằng nhiễu. Crop làm thay đổi phần ảnh nằm trong khung, còn occlusion giữ khung ảnh và thay nội dung một vùng. [Mã nguồn hai phép biến đổi](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb)

![Cùng một ảnh biển báo gốc và năm phiên bản sau augmentation A0 đến A4](../final_results/03-resnet34-augmentation/figures/fig0_augmentation_samples.png)

*Hình minh họa một lần lấy mẫu ngẫu nhiên từ mỗi pipeline.*

## 3. Kết quả trên bảy kịch bản

Các ô là **Top-1 (%)** trên cùng tập test GTSRB. Số in đậm là kết quả cao nhất trong mỗi hàng. Bảng kết quả và hình bên dưới lấy từ đầu ra của benchmark đã chạy trên Kaggle. [Bảng kết quả đầy đủ](../final_results/03-resnet34-augmentation/results/aug_benchmark_summary.csv)

| Kịch bản | A0 · Nhẹ | A1 · Tổng quát | A2 · Ánh sáng | A3 · Che khuất | A4 · Kết hợp |
|---|---:|---:|---:|---:|---:|
| Ảnh sạch | 99,21 | 98,94 | **99,31** | 99,30 | 99,20 |
| Bóng đổ | 95,65 | **98,74** | 98,08 | 98,52 | 98,55 |
| Ánh sáng tự nhiên | 86,03 | 88,41 | **96,52** | 86,55 | 96,42 |
| Ánh sáng ngoài phân phối (Sunbeam) | 52,20 | 69,90 | **96,58** | 67,50 | 95,43 |
| RP2 Patch | 77,47 | 90,90 | 70,03 | 96,57 | **97,41** |
| Che khuất 40% | 9,95 | 55,22 | 18,68 | 68,71 | **69,73** |
| Cắt ảnh 50% | 88,02 | 86,90 | 75,25 | **97,97** | 97,74 |
| **Trung bình 7 kịch bản** | 72,65 | 84,14 | 79,21 | 87,87 | **93,50** |

![Bản đồ nhiệt Top-1 của năm cấu hình augmentation trên bảy kịch bản](../final_results/03-resnet34-augmentation/figures/fig3_aug_heatmap.png)

## 4. Ưu và nhược điểm theo số liệu

| Cấu hình | Ưu điểm quan sát được | Nhược điểm quan sát được |
|---|---|---|
| **A0** | Pipeline đơn giản, đạt **99,21%** trên ảnh sạch, phù hợp làm mốc so sánh. | Dễ giảm accuracy khi mất thông tin hoặc đổi ánh sáng mạnh. Che khuất 40% chỉ đạt **9,95%**, Sunbeam **52,20%**. |
| **A1** | Dùng các phép chuẩn có sẵn. Che khuất tăng từ **9,95% lên 55,22%** so với A0. A1 đạt Top-1 cao nhất khi có bóng đổ (**98,74%**). | Hiệu quả yếu hơn các pipeline chuyên biệt ở ánh sáng tự nhiên, Sunbeam và che khuất 40%. Cắt ảnh 50% đạt **86,90%**, giảm **1,12 điểm phần trăm** so với A0. |
| **A2** | Đạt Top-1 cao nhất ở cả ánh sáng tự nhiên (**96,52%**) và Sunbeam (**96,58%**). | Che khuất 40% chỉ đạt **18,68%**. So với A0, RP2 giảm **7,44 điểm** và cắt ảnh 50% giảm **12,77 điểm**. |
| **A3** | Che khuất 40% đạt **68,71%** và cắt ảnh 50% đạt mức cao nhất (**97,97%**). RP2 đạt **96,57%**. | Sunbeam đạt **67,50%**, thấp hơn rõ rệt so với **96,58%** của A2. |
| **A4** | Đạt **93,50%** trung bình, cao nhất trong năm cấu hình. So với A0, tăng **20,85 điểm** trung bình và **59,78 điểm** khi che khuất 40%. | Điểm Sunbeam thấp hơn A2 **1,15 điểm**, và điểm cắt ảnh thấp hơn A3 **0,23 điểm**. Pipeline có nhiều phép biến đổi và tham số hơn A0/A1. |

[Số liệu và biểu đồ của benchmark augmentation](../final_results/03-resnet34-augmentation/results/aug_benchmark_summary.csv)

## 5. Cách diễn giải trong báo cáo

A2 và A3 cho thấy độ bền vững cải thiện chủ yếu ở các dạng nhiễu mà pipeline đưa vào huấn luyện. A2 xử lý hai kịch bản ánh sáng tốt nhất, còn A3 phù hợp hơn với che khuất và cắt ảnh. Kết hợp hai hướng trong A4 tạo ra cấu hình cân bằng hơn, đạt **93,50% Top-1 trung bình** và giữ Top-1 ảnh sạch ở **99,20%**, gần với **99,21%** của A0. [Bảng kết quả augmentation](../final_results/03-resnet34-augmentation/results/aug_benchmark_summary.csv)

Các pipeline được so sánh theo cấu hình hoàn chỉnh. A2 và A3 khác nhau cả về `ColorJitter` lẫn biến đổi chuyên biệt, còn A0 dùng quy tắc chọn checkpoint khác A1–A4. Chênh lệch quan sát được vì vậy phản ánh toàn bộ pipeline và quy trình chọn checkpoint. Để đo riêng đóng góp của một phép biến đổi, cần giữ nguyên các tùy chọn còn lại và quy tắc chọn checkpoint.

Số liệu A2 thấp ở che khuất cho thấy **đánh đổi giữa các loại nhiễu**. Với A4, từ epoch 18 đến 20, train loss giảm từ 0,3986 xuống 0,3927 còn điểm validation tổng hợp giảm từ 89,40% xuống 89,12%. Đây là mức giảm nhẹ cuối quá trình huấn luyện và benchmark đã chọn checkpoint ở epoch 18. Kết quả của một lần chạy cho thấy sự khác nhau giữa các cấu hình trên GTSRB trong bảy điều kiện đã thử. [Log huấn luyện A4](../final_results/02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb)
