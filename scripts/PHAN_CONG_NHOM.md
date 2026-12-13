# Phân công thuyết trình đồ án nhận dạng biển báo GTSRB

Nhóm chia nghiên cứu PartLight thành hai giai đoạn. **Khánh và Hiến phụ trách ResNet-18 từ v1 đến v2.1. Văn phụ trách ResNet-34 từ v3 đến v3.1.** Long phụ trách thí nghiệm tăng cường dữ liệu và Hiến phụ trách chính triển khai web.

| Thành viên | Câu hỏi nghiên cứu | Phần phụ trách và sản phẩm trình bày |
|---|---|---|
| **Khánh** | Trên ResNet-18, LAMDA cải thiện gì so với huấn luyện bằng cross-entropy, và PartLight v1 đưa tín hiệu theo vùng vào huấn luyện như thế nào? | Phụ trách chính huấn luyện ResNet-18 và nghiên cứu **PartLight v1**. Trình bày sơ đồ ResNet-18, kết quả **benchmark 01** và sơ đồ nhánh cục bộ dùng cả bốn vùng trong loss của v1. [Tài liệu LAMDA và ResNet](LAMDA_GTSRB.md) · [Tài liệu PartLight](PARTLIGHT_GTSRB.md) |
| **Hiến** | Từ v1 đến v2.1, cơ chế chọn vùng và quy tắc chọn checkpoint thay đổi ra sao? Che khuất và ánh sáng thay đổi theo hướng nào trong các lần thử đầu? | Phụ trách nghiên cứu **PartLight v2–v2.1** cùng Khánh. Giải thích vì sao v2 chỉ dùng ba vùng có loss nhỏ nhất, v2.1 giữ top-3 và đổi cách chọn checkpoint. Trình bày bảng kết quả v1–v2.1, sau đó phụ trách chính tích hợp checkpoint, kiểm tra dự đoán và demo web. [Các thử nghiệm PartLight ban đầu](PARTLIGHT_GTSRB.md#4-kết-quả-các-thử-nghiệm-ban-đầu) |
| **Long** | Mỗi cách tăng cường ánh sáng, che khuất và kết hợp hai hướng có lợi trong những kịch bản nào? | Phụ trách nghiên cứu tăng cường dữ liệu. Dùng biểu đồ A0–A4 của **benchmark 03** để giải thích thế mạnh và giới hạn của từng cấu hình, rồi lý giải việc dùng cấu hình kết hợp làm mốc đối chứng. [Tài liệu tăng cường dữ liệu](TANG_CUONG_DU_LIEU_GTSRB.md) |
| **Văn** | Vì sao chuyển sang ResNet-34, đưa đặc trưng vùng vào dự đoán ở v3 và chỉnh kiến trúc, loss ở v3.1? | Phụ trách chính nghiên cứu **PartLight v3–v3.1**. Dùng sơ đồ để chỉ vị trí nhánh fusion và các cấu hình thay đổi, rồi đối chiếu **benchmark 02 và 04** với LAMDA + Aug mạnh. [Tài liệu PartLight](PARTLIGHT_GTSRB.md) |


## Phần phối hợp

- **Khánh và Hiến** thống nhất một bảng kết quả v1–v2.1. Khi giải thích kết quả, nêu rõ tập test hoặc tập con của nó từng được dùng để theo dõi hoặc chọn checkpoint ở các thử nghiệm ban đầu. Dùng benchmark 02 và 04 cho so sánh cuối trên ResNet-34.
- **Long và Văn** dùng LAMDA + Aug mạnh làm mốc chung. Long giải thích vì sao chọn cấu hình tăng cường kết hợp. Văn giải thích PartLight đem lại chênh lệch gì so với mốc đó.
- **Văn và Hiến** cùng chọn ảnh khó để minh họa nhận xét từ benchmark cuối. Văn đối chiếu kết quả nghiên cứu, Hiến kiểm tra dự đoán giữa notebook và web với cùng ảnh, checkpoint và cách tiền xử lý.

## Thời gian huấn luyện trên Kaggle

Các số dưới đây được tính bằng cách cộng thời gian ghi trong log từ **epoch 1 đến epoch cuối** của từng mô hình, rồi làm tròn đến giây. Mỗi epoch gồm huấn luyện và đánh giá định kỳ để chọn checkpoint. Chuẩn bị dữ liệu, khởi tạo phiên Kaggle, lưu checkpoint ngoài bộ đếm epoch và đánh giá test cuối nằm ngoài các số này. Notebook ghi cấu hình GPU Tesla T4.

| Thành viên | Mô hình hoặc cấu hình | Số epoch | Thời gian (giờ:phút:giây) | Log nguồn |
|---|---|---:|---:|---|
| **Khánh** | ResNet-18 baseline, cross-entropy | 15 | **0:46:01** | [Benchmark 01](../final_results/01-resnet18-lamda-baseline/gtsrb-01-resnet18-lamda-baseline.ipynb) |
| **Khánh** | ResNet-18 LAMDA | 15 | **0:45:59** | [Benchmark 01](../final_results/01-resnet18-lamda-baseline/gtsrb-01-resnet18-lamda-baseline.ipynb) |
| **Khánh** | PartLight v1 · ResNet-18 | 20 | **1:23:32** | [Notebook v1](../notebooks/resnet18/kaggle/lamdapartlight.ipynb) |
| **Hiến** | PartLight v2 · ResNet-18 | 20 | **1:24:55** | [Notebook v2](../notebooks/resnet18/kaggle/lamdapartlightv2.ipynb) |
| **Hiến** | PartLight v2.1 · ResNet-18 | 20 | **1:25:11** | [Notebook v2.1](../notebooks/resnet18/kaggle/lamdapartlightv2-1.ipynb) |
| **Long** | A0 · LAMDA ảnh sạch, dùng lại M1 | 20 ở lượt gốc | **0:42:19** | [Lượt gốc ở benchmark 02](../final_results/02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb) |
| **Long** | A1 · Augmentation chuẩn | 20 | **0:45:18** | [Benchmark 03](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) |
| **Long** | A2 · Chỉ tăng cường ánh sáng | 20 | **1:15:13** | [Benchmark 03](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) |
| **Long** | A3 · Chỉ tăng cường che khuất | 20 | **0:53:26** | [Benchmark 03](../final_results/03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) |
| **Long** | A4 · Augmentation kết hợp, dùng lại M2 | 20 ở lượt gốc | **1:13:17** | [Lượt gốc ở benchmark 02](../final_results/02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb) |
| **Văn** | PartLight v3 · ResNet-34 | 20 | **1:15:53** | [Benchmark 02](../final_results/02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb) |
| **Văn** | PartLight v3.1 · ResNet-34 | 20 | **1:16:50** | [Benchmark 04](../final_results/04-resnet34-partlight-v31/gtsrb-04-resnet34-partlight-v3-1.ipynb) |

- **Benchmark 01** chạy hai mô hình trong cùng một cell Kaggle, hết **1:32:07**. **Benchmark 02** huấn luyện M1, M2 và v3, tổng thời gian các epoch khoảng **3 giờ 11 phút 30 giây**.
- **Benchmark 03** bản cuối huấn luyện A1–A3 trong cùng một cell, hết **2:54:26**, đồng thời nạp checkpoint A0/A4 từ benchmark 02. Lần thử trước đó có log train đủ cả năm cấu hình A0–A4 trong một cell, hết **4:34:02**. [Notebook augmentation lần thử trước](../notebooks/resnet34/kaggle/gtsrb_resnet34_aug_benchmark.ipynb)
- **Benchmark 04** nạp M1/M2 và huấn luyện mới v3.1. Cell huấn luyện v3.1 hết **1:17:03**. Phần web của Hiến dùng checkpoint để suy luận nên có thể ghi thời gian dự đoán riêng nếu đo trên web. [Benchmark 04](../final_results/04-resnet34-partlight-v31/gtsrb-04-resnet34-partlight-v3-1.ipynb)

## Thứ tự trình bày

1. **Khánh** giới thiệu mô hình gốc, benchmark 01 và PartLight v1.
2. **Hiến** trình bày PartLight v2–v2.1 và các kết quả thử nghiệm trên ResNet-18.
3. **Long** trình bày benchmark tăng cường dữ liệu và mốc LAMDA + Aug mạnh.
4. **Văn** giải thích PartLight v3–v3.1 và đối chiếu kết quả cuối. **Hiến** chốt bằng demo web ngắn.
