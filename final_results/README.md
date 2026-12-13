# Kết quả cuối của bốn benchmark GTSRB

Các thư mục dưới đây lưu notebook đã chạy trên Kaggle, bảng kết quả, biểu đồ và trọng số. Trong từng benchmark, `checkpoints/` chứa trọng số và các tệp OpenCLIP đã thu được, `results/` chứa CSV và tệp đánh giá `.pt` nếu có, còn `figures/` chứa các biểu đồ lấy từ output của notebook.

| Benchmark | Notebook đã chạy | Bảng kết quả | Trọng số `best` |
| --- | --- | --- | --- |
| 01 · LAMDA baseline ResNet-18 | [IPYNB](01-resnet18-lamda-baseline/gtsrb-01-resnet18-lamda-baseline.ipynb) | [CSV](01-resnet18-lamda-baseline/results/benchmark_results.csv) | [Baseline](01-resnet18-lamda-baseline/checkpoints/baseline_best.pth), [LAMDA](01-resnet18-lamda-baseline/checkpoints/lamda_best.pth) |
| 02 · PartLight v3 | [IPYNB](02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb) | [CSV](02-resnet34-partlight-v3/results/benchmark_summary.csv) | [M1](02-resnet34-partlight-v3/checkpoints/m1_paper_clean_best.pth), [M2](02-resnet34-partlight-v3/checkpoints/m2_paper_augv3_best.pth), [v3](02-resnet34-partlight-v3/checkpoints/m3_partlight_v3_best.pth) |
| 03 · Đối chứng augmentation | [IPYNB](03-resnet34-augmentation/gtsrb-03-resnet34-augmentation.ipynb) | [CSV](03-resnet34-augmentation/results/aug_benchmark_summary.csv) | [A0](03-resnet34-augmentation/checkpoints/a0_clean_best.pth), [A1](03-resnet34-augmentation/checkpoints/a1_sota_standard_best.pth), [A2](03-resnet34-augmentation/checkpoints/a2_light_only_best.pth), [A3](03-resnet34-augmentation/checkpoints/a3_occ_only_best.pth), [A4](03-resnet34-augmentation/checkpoints/a4_full_augv3_best.pth) |
| 04 · PartLight v3.1 | [IPYNB](04-resnet34-partlight-v31/gtsrb-04-resnet34-partlight-v3-1.ipynb) | [CSV](04-resnet34-partlight-v31/results/benchmark_summary_v31.csv) | [M1](04-resnet34-partlight-v31/checkpoints/m1_paper_clean_best.pth), [M2](04-resnet34-partlight-v31/checkpoints/m2_paper_augv3_best.pth), [v3.1](04-resnet34-partlight-v31/checkpoints/m3_partlight_v31_best.pth) |

## Nguồn và phạm vi lưu

- CSV 01 là tệp xuất từ Kaggle. CSV 02–04 được trích từ bảng trong output của ba notebook đã chạy và giữ độ chính xác hiển thị của bảng.
- Đã lưu đủ checkpoint `best` của cả bốn benchmark. Các checkpoint `latest` hiện có gồm M1, M2 và v3 của notebook 02, A1 của notebook 03 và v3.1 của notebook 04.
- Các tệp hỗ trợ huấn luyện lại chưa có trong bản lưu gồm hai checkpoint `latest` và hai tệp OpenCLIP của benchmark 01, cùng checkpoint `latest` của A2 và A3 ở benchmark 03.
- Output gốc trên Kaggle. [Benchmark 01](https://www.kaggle.com/code/vanton2005/gtsrb-01-resnet18-lamda-baseline/output) · [Benchmark 02](https://www.kaggle.com/code/vanton2005/gtsrb-02-resnet34-partlight-v3/output) · [Benchmark 03](https://www.kaggle.com/code/vanton2005/gtsrb-03-resnet34-augmentation/output) · [Benchmark 04](https://www.kaggle.com/code/vanton2005/gtsrb-04-resnet34-partlight-v3-1/output)
