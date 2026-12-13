# PartLight trên GTSRB · Các thay đổi kiến trúc và kết quả benchmark

PartLight được phát triển để nhận dạng biển báo khi ảnh bị nhiễu ánh sáng hoặc chỉ còn thấy một phần. Các phiên bản v1, v2 và v2.1 dùng **ResNet-18** để thử cách học đặc trưng theo vùng. Hai phiên bản **v3 và v3.1** dùng **ResNet-34** và cho đặc trưng vùng tham gia trực tiếp vào dự đoán. Tài liệu này trình bày thay đổi của nhóm, giả thuyết thiết kế và kết quả kiểm chứng. [Kiến trúc LAMDA gốc](LAMDA_GTSRB.md) · [Đối chứng tăng cường dữ liệu](TANG_CUONG_DU_LIEU_GTSRB.md)

## 1. Vì sao cần một nhánh đặc trưng vùng?

Trong LAMDA gốc, backbone tạo một vector đại diện cho toàn ảnh. Head tuyến tính nhận vector đó để dự đoán 43 lớp, còn adapter dùng vector toàn ảnh để căn chỉnh với mô tả văn bản trong lúc huấn luyện. Khi biển báo bị che hoặc lóa, mục tiêu của PartLight là khai thác thêm tín hiệu ở phần ảnh còn thấy được. Vì vậy, PartLight tách bản đồ đặc trưng cuối thành bốn vector vùng qua `AdaptiveAvgPool2d((2, 2))` và bổ sung tín hiệu giám sát theo vùng. [Notebook LAMDA ResNet-34](../notebooks/benchmarks/02-resnet34-partlight-v3.ipynb) · [Notebook PartLight v1](../notebooks/resnet18/kaggle/lamdapartlight.ipynb)

## 2. Từ LAMDA gốc đến PartLight v3.1

| Phiên bản | Thay đổi chính | Lý do thiết kế |
|---|---|---|
| **v1 · ResNet-18** | Gắn IBN-a vào `layer1–2`, CBAM và DropBlock vào sau `layer3–4`, dùng GeM và cosine head. Thêm adapter toàn cục nhận đặc trưng từ hai tầng, adapter cục bộ cho bốn vùng, nguyên mẫu mô tả nhiều prompt và prototype loss kết hợp tên lớp với mô tả. Loss cục bộ lấy trung bình trên cả bốn vùng. | Dùng đặc trưng đa tỷ lệ và tín hiệu từ từng vùng để hướng model đến hình dạng, viền và ký hiệu còn thấy được. IBN và CBAM được đưa vào để thử giảm độ nhạy với thay đổi ánh sáng. |
| **v2 · ResNet-18** | Giữ đường dự đoán của v1. Loss cục bộ chỉ lấy **3/4 vùng có loss nhỏ nhất** trên mỗi ảnh. Bổ sung che khuất đa kiểu, augmentation gamma và gradient sáng, EMA và learning rate riêng cho backbone và module mới. | Giảm ảnh hưởng của vùng khó căn chỉnh lên gradient của nhánh cục bộ, đồng thời cho mô hình thấy nhiều dạng che khuất hơn khi huấn luyện. |
| **v2.1 · ResNet-18** | Giữ kiến trúc và top-3 của v2. Giảm xác suất che khuất xuống 0,45, weight decay từ `1e-2` xuống `3e-3`, và chuyển sang chọn checkpoint bằng điểm tổng hợp ảnh sạch, ánh sáng và che khuất. | Chọn checkpoint theo cả độ chính xác ảnh sạch và độ bền vững. Đây chủ yếu là thay đổi trong huấn luyện và chọn checkpoint. |
| **v3 · ResNet-34** | Chuyển backbone sang ResNet-34, mở rộng IBN đến `layer3`. Thêm **PartAttentionFusion** để bốn vector vùng tham gia trực tiếp vào logits trước cosine head. Giữ top-3 cho loss cục bộ. | Cho đầu phân loại sử dụng phần ảnh còn thông tin ngay cả khi suy luận. Benchmark v3 có thêm LAMDA + Aug mạnh làm đối chứng để đo phần chênh lệch sau khi đã tăng cường dữ liệu. |
| **v3.1 · ResNet-34** | Giữ fusion, bốn vector vùng, CBAM, GeM và cosine head. Giảm phạm vi IBN, tắt DropBlock trong huấn luyện, đổi loss cục bộ từ top-3 sang **top-2** và điều chỉnh mức điều chuẩn. | Thử giảm tác động của vùng khó căn chỉnh và hạn chế việc làm mất thêm đặc trưng trên ảnh huấn luyện đã bị che khuất. |

[v1](../notebooks/resnet18/kaggle/lamdapartlight.ipynb) · [v2](../notebooks/resnet18/kaggle/lamdapartlightv2.ipynb) · [v2.1](../notebooks/resnet18/kaggle/lamdapartlightv2-1.ipynb) · [v3](../notebooks/benchmarks/02-resnet34-partlight-v3.ipynb) · [v3.1](../notebooks/benchmarks/04-resnet34-partlight-v31.ipynb)

## 3. Sơ đồ kiến trúc và vị trí thay đổi

![Sơ đồ PartLight v3 và v3.1 với IBN, CBAM, DropBlock, nhánh GeM, pooling 2×2, fusion và cosine head](figures/partlight-v3-v31.png)

Hình theo dõi các tensor dẫn đến logits, với các ô màu vàng đánh dấu cấu hình thay đổi giữa v3 và v3.1. **DropBlock là phép điều chuẩn khi train.** Module này trả về đầu vào nguyên vẹn khi model ở chế độ đánh giá. Trong v3.1, xác suất DropBlock được đặt về 0 cả khi train. [Mã mô hình v3](../notebooks/benchmarks/02-resnet34-partlight-v3.ipynb) · [Mã mô hình v3.1](../notebooks/benchmarks/04-resnet34-partlight-v31.ipynb)

### Đọc luồng đặc trưng trong hình

1. **IBN ở các tầng đầu.** IBN-a dùng Instance Normalization trên một phần số kênh và Batch Normalization trên phần còn lại của lớp được thay thế. Instance Normalization chuẩn hóa theo từng ảnh. Thay đổi vị trí và tỷ lệ kênh dùng IBN là một cách điều chỉnh mức chuẩn hóa đặc trưng khi điều kiện ánh sáng thay đổi.
2. **CBAM sau `layer3` và `layer4`.** CBAM tính trọng số theo kênh và vị trí. Kết quả là `F3` có kích thước `[B, 256, 14, 14]` và `F4` có kích thước `[B, 512, 7, 7]` với ảnh đầu vào 224 × 224. Việc giảm trọng số vùng bị nhiễu là mục tiêu thiết kế, còn trọng số cụ thể được học từ dữ liệu.
3. **Hai đường từ `F4`.** GeM gộp toàn ảnh thành vector `z4` 512 chiều, với số mũ pooling học được. Pooling 2 × 2 tạo bốn vector vùng `P = [p1, p2, p3, p4]`, mỗi vector 512 chiều. Bốn vùng biểu diễn các phần của bản đồ đặc trưng.
4. **Fusion và head.** `PartAttentionFusion` dùng một MLP chấm điểm từng vùng rồi tính trọng số bằng Softmax trên bốn vùng. Nó chiếu tổng có trọng số của các vector vùng và cộng phần này vào `z4` với hệ số học được `α`. Cosine classifier nhận vector đã kết hợp và trả về 43 logits. v1–v2.1 đưa `z4` trực tiếp vào head, còn v3/v3.1 dùng kết quả fusion.

[Chi tiết các module trong v3](../notebooks/benchmarks/02-resnet34-partlight-v3.ipynb) · [Chi tiết các module trong v3.1](../notebooks/benchmarks/04-resnet34-partlight-v31.ipynb)

### Nhánh huấn luyện và loss cục bộ

```mermaid
flowchart LR
    F3["F3 từ layer3"] --> Z3["GeM → z3 (256 chiều)"]
    F4["F4 từ layer4"] --> Z4["GeM → z4 (512 chiều)"]
    F4 --> P["AvgPool 2×2 → 4 vector vùng"]
    Z4 --> FUSE["PartAttentionFusion"]
    P --> FUSE
    FUSE --> HEAD["Cosine head → 43 logits"]
    Z3 --> GLOBAL["Ghép z3 và vector fusion → global adapter"]
    FUSE --> GLOBAL
    P --> LOCAL["Part adapter trên 4 vùng"]
    GLOBAL --> ALIGN["Căn chỉnh toàn cục với E_desc"]
    LOCAL --> K["Chọn K loss vùng nhỏ nhất<br/>v3 dùng K=3 · v3.1 dùng K=2"]
    K --> PART["Căn chỉnh cục bộ với E_desc"]
    HEAD --> LOSS["Loss phân loại và loss nguyên mẫu"]
    classDef change fill:#fff0da,stroke:#9a6122,color:#17283c
    class K change
```

Global adapter nối đặc trưng GeM của `F3` với vector đã fusion thành đầu vào **768 chiều** rồi chiếu sang không gian văn bản. Part adapter dùng chung cho bốn vùng, tạo bốn vector để tính bốn loss căn chỉnh. Mỗi ảnh có thể chọn tập vùng khác nhau vì code chọn theo **loss nhỏ nhất đối với nhãn đúng**. Đây là một tiêu chí dựa trên tín hiệu học, khác với việc xác định bằng nhãn pixel vùng nào bị che. Top-k ở đây là số vùng tham gia loss, còn **Top-5 accuracy** là chỉ số xếp hạng lớp dự đoán. [Loss PartLight v3.1](../notebooks/benchmarks/04-resnet34-partlight-v31.ipynb)

$$
L = L_{\mathrm{CE}} +
\lambda_{\mathrm{warmup}}\big(L_{\mathrm{align\_global}}+
\lambda_{\mathrm{part}} L_{\mathrm{align\_part}}\big)
+ \mu L_{\mathrm{proto}}.
$$

Khác biệt so với loss LAMDA gốc nằm ở thành phần căn chỉnh cục bộ và mục tiêu mềm của `L_proto`. PartLight trộn độ tương đồng từ ngân hàng tên lớp với độ tương đồng từ ngân hàng mô tả đa prompt trước khi áp dụng sigmoid. Khi suy luận, các adapter phục vụ loss được bỏ qua. **Fusion vẫn dùng cả bốn vector vùng** để tính logits ở v3 và v3.1. [Loss và hàm forward của PartLight](../notebooks/benchmarks/04-resnet34-partlight-v31.ipynb)

### Thay đổi cụ thể từ v3 sang v3.1

| Vị trí hoặc thành phần | v3 | v3.1 | Giả thuyết thiết kế |
|---|---|---|---|
| **IBN trong backbone** | `layer1` 50%, `layer2` 50%, `layer3` 25% | Chỉ giữ `layer1` 25% | Giảm phạm vi normalization theo ảnh để thử giữ thêm tín hiệu đặc trưng khi một vùng ảnh bị biến đổi mạnh. |
| **DropBlock sau CBAM** | Xác suất 0,10 | Xác suất 0 | Giảm việc loại bỏ thêm đặc trưng trong train khi pipeline đã mô phỏng che khuất. |
| **Loss vùng** | `K = 3`, `λ_part = 0,30` | `K = 2`, `λ_part = 0,35` | Tập trung loss vào ít vùng có tín hiệu căn chỉnh tốt hơn. |
| **Loss phân loại** | Label smoothing 0,05 | Label smoothing 0 | Dùng nhãn cứng cho cross-entropy. Nhánh prototype vẫn tạo mục tiêu mềm để hướng dẫn logits. |
| **Điều chuẩn và tối ưu** | Adapter dropout 0,20, weight decay `3e-3`, EMA 0,995, learning rate backbone/module mới `1e-4 / 3e-4` | Adapter dropout 0,10, weight decay `2e-4`, EMA 0,99, learning rate `2e-4 / 4e-4` | Điều chỉnh đồng thời mức điều chuẩn và tốc độ cập nhật trọng số. |

[Cấu hình v3](../notebooks/benchmarks/02-resnet34-partlight-v3.ipynb) · [Cấu hình v3.1](../notebooks/benchmarks/04-resnet34-partlight-v31.ipynb)

## 4. Kết quả các thử nghiệm ban đầu

Bảng ghi Top-1 (%) trước TTA trong các notebook nghiên cứu ban đầu. Dấu `—` là kịch bản chưa được báo cáo. Ở các notebook này, tập test hoặc tập con của nó tham gia theo dõi hoặc chọn checkpoint. Các số liệu này ghi lại quá trình phát triển. Phép đối chứng chính ở mục 5 dùng validation tách theo track và dành riêng test để đánh giá cuối.

| Phiên bản | Sạch | Bóng đổ | Ánh sáng | Sunbeam | RP2 | Che 40% | Cắt 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| [ResNet-18 · PartLight v1](../notebooks/resnet18/kaggle/lamdapartlight.ipynb) | 99,60 | 99,05 | 95,41 | — | 94,47 | 54,89 | 97,51 |
| [ResNet-18 · PartLight v2](../notebooks/resnet18/kaggle/lamdapartlightv2.ipynb) | 99,48 | 99,07 | 83,35 | 70,14 | 95,15 | 62,95 | 97,27 |
| [ResNet-18 · PartLight v2.1](../notebooks/resnet18/kaggle/lamdapartlightv2-1.ipynb) | 99,55 | 98,82 | 85,56 | 74,62 | 95,25 | 65,29 | 96,01 |
| [ResNet-34 · PartLight v3, đối sánh ban đầu](../notebooks/resnet34/kaggle/lamdapartlightv3.ipynb) | 99,64 | 99,30 | 95,76 | 94,49 | 97,17 | 69,28 | 98,50 |

Trên ResNet-18, Top-1 che khuất 40% tăng từ **54,89% → 62,95% → 65,29%** qua v1, v2, v2.1. Top-5 của kịch bản tương ứng tăng từ **85,66% → 91,14% → 92,15%**. Ánh sáng tự nhiên giảm từ **95,41%** ở v1 xuống **83,35%** ở v2 rồi tăng lên **85,56%** ở v2.1. Các nhánh augmentation, loss và cách chọn checkpoint cùng thay đổi qua những lần thử này. [v1](../notebooks/resnet18/kaggle/lamdapartlight.ipynb) · [v2](../notebooks/resnet18/kaggle/lamdapartlightv2.ipynb) · [v2.1](../notebooks/resnet18/kaggle/lamdapartlightv2-1.ipynb)

## 5. Đối chứng chính với bốn benchmark cuối

| Benchmark | Câu hỏi | Kết quả chính |
|---|---|---|
| **01 · ResNet-18** | LAMDA cải thiện gì so với cross-entropy trên cùng backbone? | Ảnh sạch **99,31% → 99,53%**, bóng đổ **93,07% → 95,66%**, ánh sáng tự nhiên **75,07% → 78,65%**, RP2 **34,61% → 47,62%**. |
| **02 · ResNet-34 v3** | Kiến trúc PartLight v3 có tăng thêm độ bền vững sau khi dùng augmentation mạnh? | Top-1 trung bình **92,95%**, so với **93,50%** của LAMDA + Aug mạnh. v3 cải thiện ảnh sạch, bóng đổ và cắt ảnh so với đối chứng này. |
| **03 · Augmentation** | Tăng cường ánh sáng, che khuất và kết hợp hai hướng đem lại gì? | A2 đứng đầu ở hai kịch bản ánh sáng, A3 đứng đầu khi cắt ảnh 50%, còn A4 đạt trung bình cao nhất **93,50%** trong năm pipeline. |
| **04 · ResNet-34 v3.1** | Các điều chỉnh sau v3 có cải thiện kết quả cuối? | Top-1 trung bình **93,59%**, tăng **0,64 điểm phần trăm** so với v3 và **0,09 điểm** so với M2. |

[CSV 01](../final_results/01-resnet18-lamda-baseline/results/benchmark_results.csv) · [CSV 02](../final_results/02-resnet34-partlight-v3/results/benchmark_summary.csv) · [CSV 03](../final_results/03-resnet34-augmentation/results/aug_benchmark_summary.csv) · [CSV 04](../final_results/04-resnet34-partlight-v31/results/benchmark_summary_v31.csv)

### So sánh trực tiếp trên ResNet-34

Benchmark 02 và 04 dùng cùng cách chia train/validation theo track, cùng 12.630 ảnh test và cùng bộ bảy kịch bản. Trong benchmark 04, hai mô hình đối chứng M1/M2 được nạp lại từ checkpoint. Bảng dùng Top-1 (%) **trước TTA**. M1 là LAMDA theo cấu hình đối chứng gốc của đồ án. M2 giữ kiến trúc và loss của M1, dùng augmentation mạnh và chọn checkpoint bằng điểm validation tổng hợp. Cả v3 và v3.1 dùng augmentation mạnh và cùng quy tắc chọn checkpoint tổng hợp như M2. [Benchmark 02](../final_results/02-resnet34-partlight-v3/gtsrb-02-resnet34-partlight-v3.ipynb) · [Benchmark 04](../final_results/04-resnet34-partlight-v31/gtsrb-04-resnet34-partlight-v3-1.ipynb)

| Kịch bản | M1 · LAMDA | M2 · LAMDA + Aug | PartLight v3 | PartLight v3.1 | Δ v3.1 − v3 (điểm %) |
|---|---:|---:|---:|---:|---:|
| Ảnh sạch | 99,21 | 99,20 | **99,48** | 99,33 | −0,15 |
| Bóng đổ | 95,65 | 98,55 | **99,20** | 98,97 | −0,23 |
| Ánh sáng tự nhiên | 86,03 | 96,42 | 95,90 | **96,73** | +0,83 |
| Sunbeam | 52,20 | 95,43 | 94,69 | **95,87** | +1,18 |
| RP2 Patch | 77,47 | **97,41** | 96,64 | 97,36 | +0,72 |
| Che khuất 40% | 9,95 | **69,73** | 66,78 | 69,22 | +2,44 |
| Cắt ảnh 50% | 88,02 | 97,74 | **97,98** | 97,67 | −0,31 |
| **Trung bình 7 kịch bản** | **72,65** | **93,50** | **92,95** | **93,59** | **+0,64** |

Các chênh lệch trong cột cuối được tính từ Top-1 đã làm tròn. V3.1 cải thiện **4/7 kịch bản** so với v3. Ở che khuất 40%, đối chiếu dự đoán trên cùng 12.630 ảnh cho thấy v3.1 sửa đúng **1.044** ảnh mà v3 đoán sai, đồng thời mất **736** ảnh v3 từng đoán đúng, tức đúng thêm **308 ảnh**. Dù vậy, Top-1 của v3.1 ở kịch bản này vẫn thấp hơn M2 **0,51 điểm**. Macro-F1 của v3.1 lại cao hơn M2 trong cùng kịch bản (**62,63% so với 62,04%**). [Dự đoán v3](../final_results/02-resnet34-partlight-v3/results/final_test_benchmark.pt) · [Dự đoán v3.1](../final_results/04-resnet34-partlight-v31/results/final_test_benchmark_v31.pt) · [Macro-F1 M2/A4](../final_results/03-resnet34-augmentation/results/aug_benchmark_summary.csv)

![Biểu đồ so sánh Top-1 và Top-5 của các mô hình trong benchmark v3.1](../final_results/04-resnet34-partlight-v31/figures/fig2_ablation_top1_top5.png)

M2 giảm **0,01 điểm** trên ảnh sạch và tăng ở cả sáu kịch bản biến đổi so với M1. Điểm thấp hơn trên ảnh che khuất cho thấy đây vẫn là kịch bản khó. Để kiểm tra overfitting trong quá trình huấn luyện, cần so sánh diễn biến loss và metric giữa train và validation theo từng epoch. Bảng kết quả test cuối chỉ đo độ chính xác theo từng kịch bản. [Top-1 M1 và M2](../final_results/04-resnet34-partlight-v31/results/benchmark_summary_v31.csv)

## 6. Kết luận để trình bày

Đối chứng cho thấy LAMDA tăng từ **72,65% lên 93,50%** khi chuyển sang cấu hình augmentation mạnh và quy tắc chọn checkpoint tổng hợp. Nhánh vùng trong v3 đưa tín hiệu cục bộ vào trực tiếp lúc dự đoán, song v3 đạt **92,95%** trung bình. V3.1 thu hẹp mức hụt khi che khuất và cải thiện ở hai kịch bản ánh sáng, đạt **93,59%**, cao nhất theo Top-1 trung bình trong bốn cấu hình ResNet-34 đối chiếu. Mức tăng so với M2 là **0,09 điểm phần trăm**, nên đóng góp của v3.1 được thấy rõ hơn khi đọc theo từng kịch bản. Vì v3.1 đổi nhiều thành phần cùng lúc, kết quả đo hiệu quả của **cấu hình tổng thể**. Muốn gán mức tăng cho top-k, IBN hay DropBlock riêng lẻ cần thí nghiệm chỉ thay một thành phần giữa các lần chạy. [CSV v3](../final_results/02-resnet34-partlight-v3/results/benchmark_summary.csv) · [CSV v3.1](../final_results/04-resnet34-partlight-v31/results/benchmark_summary_v31.csv)
