# Kiến trúc và quy trình huấn luyện LAMDA trên GTSRB

LAMDA (*Language-Anchored Model for Direction Alignment*) là phương pháp huấn luyện mô hình phân loại biển báo bằng tín hiệu hướng dẫn từ văn bản. Bài báo của Pedram MohajerAnsari, Amir Salarpour và Mert D. Pesé dùng hai ngân hàng nguyên mẫu văn bản để hướng dẫn mô hình học đặc trưng ảnh. Mô hình triển khai nhận ảnh biển báo và trả về điểm dự đoán cho từng lớp. [Bài báo LAMDA, mục III–IV](../Paper/2608.08815v1.pdf)

## 1. Tập dữ liệu GTSRB

**GTSRB** là *German Traffic Sign Recognition Benchmark*. Mỗi mẫu là một ảnh màu đã cắt quanh một biển báo giao thông ở Đức, kèm một nhãn trong **43 lớp**. Nhãn là số nguyên từ **0 đến 42**, chẳng hạn lớp 2 là giới hạn tốc độ 50 km/h, lớp 14 là STOP và lớp 17 là cấm đi vào. Tác vụ của bài báo là dự đoán lớp của biển báo đã được cung cấp trong ảnh. [Mô tả dữ liệu GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsrb--german-traffic-sign-recognition-benchmark) · [Bài báo LAMDA, mục IV](../Paper/2608.08815v1.pdf)

### Tệp ảnh, nhãn và track

- **Ảnh.** Bản phân phối gốc lưu ảnh dưới dạng `.ppm`. Kích thước ảnh thay đổi, từ khoảng 15 × 15 đến 250 × 250 pixel. Ảnh có thể khác tỷ lệ khung hình và chứa một phần nền quanh biển báo.
- **Nhãn.** Tập huấn luyện có thư mục theo lớp, ví dụ `00002/`. Tệp chú thích có tên ảnh, chiều rộng, chiều cao, tọa độ vùng biển báo và `ClassId`. Mô hình LAMDA dùng nhãn lớp để học phân loại. Tọa độ trong tệp chú thích mô tả vùng biển báo trong ảnh gốc.
- **Track.** Một track trong tập huấn luyện gồm 30 ảnh chụp cùng một biển báo vật lý. Tên tệp mang mã track và chỉ số khung hình, chẳng hạn `00000_00007.ppm`. Các khung hình cùng track có nội dung gần nhau vì chúng ghi lại cùng một biển báo.

[Cấu trúc dữ liệu GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsrb--german-traffic-sign-recognition-benchmark)

### Dữ liệu trong giao thức của bài báo

Bản phân phối đầy đủ của GTSRB có **39.209 ảnh huấn luyện** và **12.630 ảnh test**. Đây là số lượng của bộ dữ liệu phát hành. Mục IV của paper mô tả việc dùng tập huấn luyện sạch tiêu chuẩn của benchmark và báo cáo Top-1 trên bốn điều kiện đánh giá. Paper còn dùng tập con **16 lớp của LISA** để kiểm tra phương pháp trên một bộ biển báo khác. Phần tạo mô tả và nguyên mẫu chỉ lấy thông tin từ tập huấn luyện. [Số ảnh của bản phân phối đầy đủ](https://galilai-group.github.io/stable-datasets/datasets/gtsrb/) · [Bài báo LAMDA, mục III–IV](../Paper/2608.08815v1.pdf)

## 2. Đầu vào và đầu ra

| Giai đoạn | Đầu vào | Đầu ra |
|---|---|---|
| Tạo nguyên mẫu văn bản | Ảnh đại diện lấy từ tập huấn luyện và tên của 43 lớp | Hai ma trận cố định `E_desc` và `E_name`, mỗi ma trận có kích thước `[43, D]` |
| Huấn luyện mô hình ảnh | Ảnh RGB, nhãn đúng và hai ma trận nguyên mẫu đã tạo | Logits của 43 lớp, vector ảnh chiếu sang không gian văn bản và giá trị loss để cập nhật trọng số |
| Suy luận | Một ảnh RGB của biển báo | 43 logits. Nhãn dự đoán là chỉ số có logit lớn nhất |

Paper biểu diễn một ảnh đầu vào dưới dạng `H × W × 3`. Trong cách bố trí tensor kênh trước thường dùng với PyTorch, batch ảnh có dạng `[B, 3, H, W]`, batch nhãn có dạng `[B]` và đầu ra GTSRB có dạng `[B, 43]`. Bài báo dùng ký hiệu `D` cho chiều không gian văn bản. Chiều này do text encoder quyết định, còn chiều ẩn 512 của adapter là một thông số riêng. `argmax` trên 43 logits cho biết lớp được mô hình xếp cao nhất. [Bài báo LAMDA, mục III](../Paper/2608.08815v1.pdf)

## 3. Kiến trúc LAMDA

### Nhánh thị giác và phân loại

Backbone nhận ảnh `x` và tạo vector đặc trưng `z = fθ(x)`. Đầu phân loại tuyến tính nhận `z` rồi tạo logits `o = hW(z)` cho 43 lớp GTSRB. Bài báo khảo sát ResNet-18, ResNet-34, Swin-T và ViT-B/16. Với hai kiến trúc ResNet tiêu chuẩn, vector đưa vào đầu phân loại có 512 chiều. [Bài báo LAMDA, mục III–IV](../Paper/2608.08815v1.pdf) · [Bài báo ResNet](https://arxiv.org/abs/1512.03385)

### Kiến trúc ResNet-18 và ResNet-34 theo từng tầng

Cả hai model dùng một cụm lớp đầu vào (*stem*), bốn nhóm khối residual, pooling trung bình toàn cục và đầu phân loại. ResNet-18 có **8 BasicBlock** theo cấu hình **[2, 2, 2, 2]**. ResNet-34 có **16 BasicBlock** theo cấu hình **[3, 4, 6, 3]**. Hai backbone dùng cùng số kênh và cùng kích thước không gian ở đầu ra của mỗi nhóm. ResNet-34 tăng độ sâu bằng cách đặt nhiều block hơn trong từng nhóm. [Bài báo ResNet](https://arxiv.org/abs/1512.03385) · [Mã nguồn ResNet của TorchVision](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)

![Sơ đồ hai backbone với số BasicBlock và kích thước đầu ra của từng nhóm lớp](figures/resnet18-resnet34.png)

*Hình minh họa kích thước các tầng ResNet với ảnh RGB 224 × 224. Trong phần định nghĩa LAMDA, paper dùng kích thước tổng quát H × W.*

| Tầng | Phép biến đổi | ResNet-18 | ResNet-34 | Đầu ra trong ví dụ |
|---|---|---:|---:|---|
| Input | Ảnh RGB đã resize và chuẩn hóa | | | `3 × 224 × 224` |
| `conv1 → bn1 → relu` | Conv 7 × 7, 64 kênh, stride 2, padding 3, tiếp theo là BatchNorm và ReLU | | | `64 × 112 × 112` |
| `maxpool` | MaxPool 3 × 3, stride 2, padding 1 | | | `64 × 56 × 56` |
| `layer1` | BasicBlock 64 kênh, giữ kích thước | 2 block | 3 block | `64 × 56 × 56` |
| `layer2` | BasicBlock 128 kênh, block đầu dùng stride 2 | 2 block | 4 block | `128 × 28 × 28` |
| `layer3` | BasicBlock 256 kênh, block đầu dùng stride 2 | 2 block | 6 block | `256 × 14 × 14` |
| `layer4` | BasicBlock 512 kênh, block đầu dùng stride 2 | 2 block | 3 block | `512 × 7 × 7` |
| `avgpool → flatten` | Trung bình mỗi bản đồ đặc trưng qua toàn bộ vùng 7 × 7 | | | `512 × 1 × 1 → 512` |
| Đầu phân loại GTSRB | `Linear(512, 43)` | | | `43 logits` |

Quy ước đếm độ sâu của ResNet gồm convolution ở stem, hai convolution trên nhánh chính của mỗi BasicBlock và một lớp tuyến tính cuối. ResNet-18 có **1 + 2 × 8 + 1 = 18** lớp theo quy ước này. ResNet-34 có **1 + 2 × 16 + 1 = 34**. Các lớp BatchNorm, ReLU, pooling và convolution chiếu trên shortcut nằm ngoài phép đếm đó. [Bài báo ResNet](https://arxiv.org/abs/1512.03385)

### BasicBlock hoạt động như thế nào?

Mỗi block có hai đường nhận cùng đầu vào `x`. Nhánh chính chạy **Conv 3 × 3 → BatchNorm → ReLU → Conv 3 × 3 → BatchNorm** để học phần dư `F(x)`. Đường tắt (*shortcut*) đưa `x` đến phép cộng. Block trả về `ReLU(F(x) + shortcut(x))`. Cơ chế này cho phép tín hiệu và gradient đi qua đường tắt, đồng thời để nhánh chính học phần thay đổi cần bổ sung. [Bài báo ResNet](https://arxiv.org/abs/1512.03385) · [BasicBlock trong TorchVision](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py#L59)

![Sơ đồ BasicBlock gồm hai convolution và shortcut trước phép cộng](figures/resnet-basicblock.png)

- **Trong cùng nhóm lớp**, nếu số kênh và kích thước ảnh giữ nguyên, shortcut dùng `Identity`. Chẳng hạn một block ở `layer1` nhận và trả về `64 × 56 × 56`.
- **Khi sang nhóm mới**, convolution 3 × 3 đầu tiên của nhánh chính dùng stride 2. Shortcut dùng convolution 1 × 1 với stride 2 và BatchNorm để hai nhánh có cùng kích thước trước phép cộng. Ví dụ block đầu của `layer2` biến `64 × 56 × 56` thành `128 × 28 × 28`.

[Mã nguồn tạo từng nhóm lớp của TorchVision](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)

### Adapter và hai ngân hàng văn bản

Adapter là MLP hai tầng với chiều ẩn 512 theo bài báo, có Batch Normalization và ReLU. Nó chiếu `z` sang vector `t̂` có cùng chiều với nguyên mẫu văn bản rồi chuẩn hóa L2. Khi huấn luyện, gradient từ loss căn chỉnh theo nhánh adapter đi ngược về backbone và tác động lên đặc trưng ảnh.

| Ngân hàng | Cách tạo trong bài báo | Công dụng |
|---|---|---|
| `E_desc` | NVILA tạo mô tả hình dạng, màu, viền và ký hiệu từ ảnh đại diện của từng lớp trong tập train. Tác giả lọc mô tả trùng và đưa mô tả vào mẫu câu thống nhất trước khi mã hóa. | Căn chỉnh đặc trưng ảnh với mô tả ngoại hình của lớp đúng. |
| `E_name` | Tên ngắn của từng lớp như *speed limit 50* hoặc *no entry* được đưa vào mẫu câu tương ứng trước khi mã hóa. | Tạo mục tiêu mềm cho đầu phân loại dựa trên độ tương đồng giữa các tên lớp. |

Cả hai nhánh văn bản dùng chung một OpenCLIP text encoder đóng băng. Tác giả mã hóa từng câu, lấy trung bình các vector theo từng lớp và chuẩn hóa L2 để thu được một nguyên mẫu cho lớp đó. Hai ngân hàng được tính trước khi huấn luyện mô hình ảnh và giữ cố định. [Bài báo LAMDA, mục III và Hình 2](../Paper/2608.08815v1.pdf)

## 4. Quy trình huấn luyện của bài báo

1. **Tạo ngân hàng văn bản trước khi tối ưu mô hình ảnh.** Với từng lớp, tác giả dùng NVILA để mô tả ảnh đại diện trong tập train và chuẩn bị tên lớp ngắn. Các câu được đưa vào mẫu văn bản chung, mã hóa bằng OpenCLIP, gộp theo lớp và chuẩn hóa. Kết quả là hai ma trận `E_desc` và `E_name` với một vector cho mỗi lớp. Cả hai ma trận được dùng xuyên suốt quá trình huấn luyện.
2. **Chạy xuôi một batch ảnh sạch.** Backbone tính đặc trưng `z` cho từng ảnh. Head tuyến tính biến `z` thành logits `o`. Cùng lúc đó, adapter chiếu `z` sang không gian văn bản và chuẩn hóa thành `t̂`. GTSRB vẫn là bài toán một nhãn cho mỗi ảnh.
3. **Tính loss phân loại và hai loss phụ.** Cross-entropy so logits với nhãn đúng. Alignment loss so vector ảnh `t̂` với các nguyên mẫu mô tả. Prototype loss lấy nguyên mẫu tên của lớp đúng, so với toàn bộ ngân hàng tên để tạo mục tiêu mềm, rồi đưa mục tiêu đó vào loss của head.
4. **Truyền gradient và cập nhật trọng số.** Alignment loss cập nhật adapter và backbone. Cross-entropy và prototype loss cập nhật head và backbone. NVILA, OpenCLIP và các nguyên mẫu đứng ngoài bước cập nhật trọng số. Tác giả tăng tuyến tính hệ số `λ` của alignment loss trong các epoch đầu. Cấu hình chính dùng `λ = 1` và `μ = 1`, còn baseline chỉ dùng cross-entropy tương ứng với `λ = μ = 0`.
5. **Đánh giá trên các điều kiện riêng.** Tác giả dùng cùng lịch huấn luyện, augmentation và ngân sách dữ liệu cho các phương pháp đối chiếu. Dữ liệu huấn luyện là ảnh sạch. Bóng đổ, nhiễu ánh sáng tự nhiên và RP2 xuất hiện trong các tập đánh giá đối kháng, được tạo trước trên các mô hình mục tiêu cố định và giữ nguyên khi so sánh.
6. **Chạy suy luận theo đường phân loại chính.** Ảnh đi qua backbone và head để trả về logits. Các nhánh adapter và văn bản đã hoàn thành vai trò hướng dẫn trong huấn luyện. Kiến trúc dùng để suy luận vì vậy giữ nguyên đường phân loại của mô hình ảnh tương ứng.

[Bài báo LAMDA, mục III–IV](../Paper/2608.08815v1.pdf)

**Mức chi tiết của giao thức.** PDF mô tả lịch huấn luyện dùng chung và quy luật warmup của `λ`. Các giá trị cụ thể cho số epoch, batch size, optimizer và learning rate không được nêu trong phần phương pháp và thiết lập thực nghiệm của PDF này. [Bài báo LAMDA, mục III–IV](../Paper/2608.08815v1.pdf)

### Ba hàm mất mát

$$
\begin{aligned}
L_{\mathrm{CE}} &= \mathrm{CE}(o,y),\\
L_{\mathrm{align}} &= \mathrm{CE}(\hat{t}E_{\mathrm{desc}}^{\mathsf T}/\tau, y),\\
q &= \sigma(e^{\mathrm{name}}_y E_{\mathrm{name}}^{\mathsf T}/\tau_p),\\
L_{\mathrm{proto}} &= \mathrm{BCEWithLogits}(o/\tau_s,q),\\
L &= L_{\mathrm{CE}} + \lambda L_{\mathrm{align}} + \mu L_{\mathrm{proto}}.
\end{aligned}
$$

Ở đây, $y$ là lớp đúng, $o$ là logits của đầu phân loại và $\hat{t}$ là vector đầu ra đã chuẩn hóa của adapter. $\tau$, $\tau_p$ và $\tau_s$ là các hệ số nhiệt độ. Trong alignment loss, tích vô hướng giữa hai vector đã chuẩn hóa tương ứng với cosine similarity. Trong prototype loss, $\sigma$ là sigmoid theo từng phần tử. Mỗi phần tử của $q$ biểu diễn một mục tiêu mềm độc lập, nên tổng các phần tử có thể khác 1. Tín hiệu này điều chỉnh điểm của các lớp có quan hệ ngữ nghĩa, trong khi cross-entropy vẫn trực tiếp hướng mô hình về nhãn đúng. [Bài báo LAMDA, mục III](../Paper/2608.08815v1.pdf)

## 5. Kết quả thực nghiệm do bài báo công bố

### GTSRB · Bảng III

Chỉ số chính là **Top-1 accuracy**, tức tỷ lệ ảnh mà lớp được chấm điểm cao nhất khớp với nhãn thật. Bài báo báo cáo điểm baseline chỉ dùng cross-entropy và chênh lệch của LAMDA so với baseline. Trong bảng dưới đây, điểm LAMDA được tính bằng **baseline + chênh lệch** từ Bảng III, rồi làm tròn đến hai chữ số thập phân. Mỗi ô có dạng **baseline → LAMDA (+ điểm phần trăm)**. [Bài báo LAMDA, Bảng III](../Paper/2608.08815v1.pdf)

| Backbone | Ảnh sạch | Ánh sáng tự nhiên | Bóng đổ | RP2 |
|---|---:|---:|---:|---:|
| ResNet-18 | 96,01 → 99,99 (+3,98) | 75,77 → 79,41 (+3,64) | 61,38 → 73,88 (+12,50) | 50,43 → 54,78 (+4,35) |
| ResNet-34 | 96,08 → 99,99 (+3,91) | 73,83 → 76,10 (+2,27) | 56,66 → 65,94 (+9,28) | 55,27 → 60,36 (+5,09) |
| Swin-T | 99,48 → 99,99 (+0,51) | 75,63 → 76,62 (+1,00) | 71,07 → 74,39 (+3,32) | 66,91 → 69,13 (+2,22) |
| ViT-B/16 | 98,98 → 99,99 (+1,01) | 71,12 → 75,41 (+4,29) | 68,11 → 76,34 (+8,23) | 58,91 → 60,80 (+1,89) |

LAMDA tăng Top-1 ở cả bốn điều kiện trên cả bốn backbone GTSRB trong Bảng III. Mức tăng lớn nhất với ResNet-18 và ResNet-34 nằm ở bóng đổ, lần lượt **+12,50** và **+9,28 điểm phần trăm**. Accuracy sau cải thiện vẫn phụ thuộc vào độ khó của từng điều kiện. Ví dụ, ResNet-34 đạt **99,99%** trên ảnh sạch và **60,36%** trên RP2. [Bài báo LAMDA, mục IV và Bảng III](../Paper/2608.08815v1.pdf)

### LISA · Bảng IV

LISA là phép kiểm tra bổ sung trên tập con 16 lớp. Cùng cấu hình `λ = 1, μ = 1` cải thiện ba điều kiện đối kháng trên cả bốn backbone. Accuracy ảnh sạch tăng ở ba backbone và giảm **0,23 điểm phần trăm** ở ResNet-18. Mức tăng nổi bật trên LISA là nhiễu ánh sáng tự nhiên của ResNet-34, từ **42,27% lên 55,48%**, tương đương **+13,20 điểm phần trăm**. Đây là kết quả trên LISA. [Bài báo LAMDA, Bảng IV](../Paper/2608.08815v1.pdf)

### Phân tích đóng góp và thử nghiệm vật lý

- **Thay đổi từng loss.** Tác giả thử tám tổ hợp khác baseline từ `λ, μ ∈ {0, 1, 2}` trên hai tập dữ liệu và bốn backbone, với tổng cộng 72 mô hình khi tính cả baseline. Cấu hình **(1, 1)** cho kết quả tổng thể tốt nhất trong các tổ hợp được khảo sát. Trên GTSRB, cấu hình chỉ dùng prototype loss tạo mức tăng với bóng đổ lớn hơn cấu hình chỉ dùng alignment loss trên cả bốn backbone. Tác giả cũng báo cáo rằng việc tăng đồng thời hai hệ số lên 2 có thể làm giảm accuracy ở một số điều kiện. [Bài báo LAMDA, mục V và Hình 3](../Paper/2608.08815v1.pdf)
- **Kiểm tra nội dung nguyên mẫu.** Khi thay ngân hàng ngôn ngữ đúng lớp bằng ngân hàng có nội dung không liên quan nhưng cùng số chiều trên GTSRB ResNet-18, tác giả báo cáo accuracy với bóng đổ giảm **6,41 điểm** so với baseline. Ngân hàng có mô tả đúng lớp cho kết quả **tăng 12,50 điểm** trong cùng điều kiện. Phép đối chứng này kiểm tra vai trò của nội dung ngữ nghĩa trong tín hiệu hướng dẫn. [Bài báo LAMDA, mục V-A](../Paper/2608.08815v1.pdf)
- **Thử nghiệm vật lý.** Với ảnh chụp một biển báo thực dưới tác động RP2, tác giả đánh giá bốn backbone ở bốn khoảng cách, tổng cộng 16 trường hợp cho mỗi phương pháp. Baseline đúng **6/16 (37,5%)** và LAMDA đúng **12/16 (75,0%)**. Đây là phép thử riêng với quy mô nhỏ. [Bài báo LAMDA, mục VI và Hình 4](../Paper/2608.08815v1.pdf)

Phạm vi kết luận của bài báo là các dữ liệu, backbone và điều kiện đánh giá đã khảo sát. Các ví dụ đối kháng trong benchmark được tạo trên mô hình mục tiêu cố định rồi chuyển sang mô hình đánh giá. Tác giả để việc kiểm tra đối thủ thích nghi với quyền truy cập trực tiếp vào backbone cho nghiên cứu tiếp theo. [Bài báo LAMDA, mục IV và VII](../Paper/2608.08815v1.pdf)
