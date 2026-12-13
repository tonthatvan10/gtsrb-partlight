# Hỏi đáp bảo vệ đồ án GTSRB

## 1. Nhóm em giải quyết bài toán gì? Đầu vào và đầu ra của mô hình là gì?

> Nhóm em phân loại ảnh biển báo giao thông trên GTSRB. Đầu vào là ảnh RGB đã cắt quanh biển báo, được resize về 224 × 224 và chuẩn hóa. Mạng trả về 43 logits, mỗi giá trị ứng với một lớp. Lớp có logit cao nhất là dự đoán Top-1. Nhóm đánh giá cả ảnh sạch và các tình huống khó như lóa, bóng đổ, che khuất và cắt mất một phần ảnh.

Khi huấn luyện với LAMDA, nhãn đúng và các vector văn bản từ tên lớp, mô tả biển báo được dùng để tính loss. Khi suy luận, đầu vào của mô hình phân loại là ảnh. Để demo với ảnh đường phố toàn cảnh, ảnh cần được cắt quanh biển báo trước theo giao thức của bài toán. [Dữ liệu và kiến trúc LAMDA](LAMDA_GTSRB.md)

## 2. Vì sao chọn ResNet, LAMDA và tăng cường dữ liệu?

> ResNet-18 là mốc gọn để so sánh baseline cross-entropy với LAMDA trên cùng backbone. ResNet-34 có nhiều khối residual hơn và được dùng cho các đối chứng chính về augmentation và PartLight. LAMDA bổ sung thông tin tên lớp và mô tả biển báo trong huấn luyện. Augmentation giúp mô hình gặp thêm các điều kiện ánh sáng và che khuất mà nhóm muốn cải thiện.

ResNet-18 có số `BasicBlock` theo bốn stage là **2–2–2–2**, còn ResNet-34 là **3–4–6–3**. Trong benchmark 01 trên ResNet-18, LAMDA tăng Top-1 từ **99,31% lên 99,53%** trên ảnh sạch và từ **34,61% lên 47,62%** ở RP2 Patch. Chênh lệch giữa v2.1 và v3 đi kèm cả việc đổi backbone lẫn đổi kiến trúc PartLight. [Kiến trúc ResNet](LAMDA_GTSRB.md) · [Kết quả benchmark 01](../final_results/01-resnet18-lamda-baseline/results/benchmark_results.csv)

Trong benchmark 03, cấu hình chỉ tăng cường ánh sáng **A2** dẫn đầu ở ánh sáng tự nhiên và Sunbeam. Cấu hình chỉ tăng cường che khuất **A3** dẫn đầu ở cắt ảnh 50%. Nhóm dùng cấu hình kết hợp **A4** làm đối chứng vì nó có Top-1 trung bình cao nhất trong năm cấu hình (**93,50%**). [So sánh A0–A4](TANG_CUONG_DU_LIEU_GTSRB.md)

## 3. Nhóm đã custom những gì, và mỗi thay đổi giúp giải quyết vấn đề nào?

> Khi một phần biển báo bị che hoặc lóa, hình dạng, viền hoặc ký hiệu ở phần còn nhìn thấy vẫn có thể giúp nhận dạng. Nhóm thêm tín hiệu theo vùng để khai thác phần thông tin đó. Từ v3, bốn vector vùng được kết hợp với vector toàn ảnh ngay trước đầu phân loại. V3.1 giữ đường dự đoán này và điều chỉnh cách huấn luyện.

| Phiên bản | Thay đổi cần chỉ trên sơ đồ | Lý do thiết kế |
|---|---|---|
| **v1 · ResNet-18** | Thêm adapter toàn cục và adapter cục bộ trên bốn vùng. Loss cục bộ dùng cả bốn vùng. Thêm IBN, CBAM, DropBlock, GeM và cosine head. | Hướng mô hình học từ đặc trưng toàn ảnh và từng vùng. Thử giảm độ nhạy với thay đổi ánh sáng. |
| **v2 · ResNet-18** | Loss cục bộ chọn ba vùng có loss nhỏ nhất. Điều chỉnh augmentation và cách tối ưu. | Giảm ảnh hưởng của vùng khó căn chỉnh lên loss cục bộ. |
| **v2.1 · ResNet-18** | Giữ kiến trúc và top-3. Giảm xác suất che khuất, điều chỉnh weight decay và chọn checkpoint theo điểm tổng hợp. | Chọn checkpoint dựa trên ảnh sạch, ánh sáng và che khuất. |
| **v3 · ResNet-34** | Pooling 2 × 2 trên bản đồ đặc trưng tạo bốn vector vùng. `PartAttentionFusion` học trọng số cho các vector này và kết hợp với đặc trưng toàn ảnh trước cosine head. | Đưa thông tin từ các vùng còn hữu ích vào dự đoán lúc suy luận. |
| **v3.1 · ResNet-34** | Giảm phạm vi IBN, tắt DropBlock trong huấn luyện, giảm top-k trong loss cục bộ từ 3 xuống 2 và điều chỉnh mức điều chuẩn, tối ưu. | Tập trung giám sát cục bộ vào ít vùng có loss thấp hơn và giảm việc loại bỏ thêm đặc trưng trên ảnh train đã bị che. |

Nếu thầy hỏi **“v3.1 chỉ nhìn hai vùng à?”**, trả lời rằng top-2 áp dụng khi tính loss cục bộ trong huấn luyện. Khối fusion dùng cả bốn vector vùng khi dự đoán. Vì v3.1 điều chỉnh nhiều thành phần cùng lúc, benchmark đo hiệu quả tổng thể của cấu hình. [Sơ đồ và mô tả thay đổi](PARTLIGHT_GTSRB.md) · [Hình kiến trúc](figures/partlight-v3-v31.png)

## 4. Metric đánh giá là gì? Nhóm đánh giá thế nào?

- **Top-1 accuracy** là tỷ lệ ảnh có lớp dự đoán đứng đầu trùng nhãn thật. Trong benchmark ResNet-34, Top-1 trung bình là trung bình cộng của bảy điểm theo kịch bản, tính trước khi dùng TTA.
- **Top-5 accuracy** là tỷ lệ ảnh có nhãn thật xuất hiện trong năm lớp có điểm cao nhất.
- **Macro-F1** là trung bình F1 giữa các lớp. Mỗi lớp có trọng số như nhau khi lấy trung bình.

Bảy kịch bản gồm ảnh sạch, bóng đổ, ánh sáng tự nhiên, Sunbeam, RP2 Patch, che khuất 40% và cắt ảnh 50%. Benchmark ResNet-34 dùng **22.530 ảnh train**, **4.110 ảnh validation** và **12.630 ảnh test**. Train và validation chia theo *track* để các ảnh của cùng một biển báo nằm trong cùng một tập. Một số notebook nghiên cứu v1–v2.1 từng dùng tập test hoặc tập con của nó để theo dõi hoặc chọn checkpoint, nên nhóm dùng benchmark 02 và 04 làm căn cứ so sánh cuối. [Giao thức benchmark và kết quả](PARTLIGHT_GTSRB.md)

## 5. Các mô hình khác nhau thế nào? V3.1 có kết quả tốt nhất không?

| Cấu hình ResNet-34 | Khác biệt chính | Top-1 trung bình | Top-1 che khuất 40% |
|---|---|---:|---:|
| **M1 · LAMDA** | Đối chứng theo kiến trúc và loss LAMDA trong benchmark của nhóm | 72,65% | 9,95% |
| **M2 · LAMDA + Aug mạnh** | Giữ kiến trúc và loss LAMDA, thêm augmentation mạnh và chọn checkpoint theo điểm validation tổng hợp | 93,50% | **69,73%** |
| **PartLight v3** | Thêm đặc trưng vùng vào đường dự đoán | 92,95% | 66,78% |
| **PartLight v3.1** | Tinh chỉnh v3 trên cùng backbone | **93,59%** | 69,22% |

> V3.1 dẫn đầu theo Top-1 trung bình trong bốn cấu hình ResNet-34 được đối chiếu. V3.1 hơn v3 **0,64 điểm phần trăm** và hơn M2 **0,09 điểm**. Riêng che khuất 40%, v3.1 cải thiện **2,44 điểm** so với v3 và M2 vẫn dẫn đầu theo Top-1. Ở cùng kịch bản đó, Macro-F1 của v3.1 và M2 lần lượt là **62,63%** và **62,04%**.

Khi đối chiếu từng ảnh ở kịch bản che khuất, v3.1 sửa đúng **1.044** ảnh v3 đoán sai và đoán sai **736** ảnh v3 từng đoán đúng. Chênh lệch ròng là **308 ảnh** trên cùng 12.630 ảnh. [Kết quả và phân tích theo kịch bản](PARTLIGHT_GTSRB.md) · [Benchmark augmentation](TANG_CUONG_DU_LIEU_GTSRB.md)

## 6. LAMDA + Aug mạnh có bị overfitting không?

> Cuối lượt train có một dấu hiệu cần theo dõi. Từ epoch 18 đến 20, train loss của M2 giảm từ **0,3986 xuống 0,3927**, còn điểm validation tổng hợp giảm nhẹ từ **89,40% xuống 89,12%**. Nhóm chọn checkpoint ở epoch 18 theo điểm validation. Dữ liệu của lần chạy này cho thấy mức giảm nhẹ cuối quá trình train, chưa đủ để kết luận mô hình bị overfitting rõ rệt.

So với M1, M2 tăng Top-1 ở cả sáu kịch bản ảnh biến đổi và giảm **0,01 điểm** trên ảnh sạch. Kết quả che khuất vẫn thấp hơn các kịch bản khác, nên nhóm tiếp tục thử nhánh đặc trưng vùng. [Phân tích benchmark augmentation](TANG_CUONG_DU_LIEU_GTSRB.md)

## 7. Nhóm chia việc thế nào? Em trực tiếp làm gì? AI hỗ trợ phần nào?

| Thành viên | Phần phụ trách khi trả lời |
|---|---|
| **Khánh** | Huấn luyện ResNet-18, so sánh baseline với LAMDA ở benchmark 01 và trình bày PartLight v1. |
| **Hiến** | Cùng Khánh nghiên cứu giai đoạn ResNet-18, trình bày v2–v2.1 và phụ trách chính triển khai web. |
| **Long** | Nghiên cứu tăng cường dữ liệu, so sánh A0–A4 và giải thích lựa chọn cấu hình kết hợp. |
| **Văn** | Phụ trách nghiên cứu v3–v3.1, giải thích thay đổi kiến trúc và đối chiếu benchmark 02, 04. |

Văn và Hiến cùng chọn ca khó để liên hệ kết quả benchmark với dự đoán trên web. Khi được hỏi về công việc cá nhân, mỗi thành viên nêu **việc mình trực tiếp thực hiện, quyết định kỹ thuật mình giải thích được và số liệu hoặc sản phẩm mình đã kiểm tra**. Phần về AI cần trả lời theo thực tế của từng người. Có thể dùng mẫu *“Em trực tiếp phụ trách [việc cụ thể]. Em dùng AI hỗ trợ [khâu có sử dụng], sau đó em kiểm tra lại bằng [notebook, log hoặc kết quả chạy].”* [Bảng phân công](PHAN_CONG_NHOM.md)

### Câu trả lời mẫu khi thầy hỏi “Em trực tiếp làm phần nào?”

- **Khánh** — “Em huấn luyện ResNet-18 và so sánh baseline dùng cross-entropy với LAMDA. Em cũng phụ trách phần PartLight v1, trong đó loss cục bộ dùng cả bốn vùng ảnh.”
- **Hiến** — “Em cùng Khánh nghiên cứu PartLight v2 và v2.1, tập trung vào cách chọn vùng để tính loss và cách chọn checkpoint. Em phụ trách chính việc tích hợp checkpoint và triển khai mô hình lên web.”
- **Long** — “Em nghiên cứu tăng cường dữ liệu và so sánh năm cấu hình A0–A4. Em phân tích cấu hình nào hiệu quả hơn khi ảnh bị đổi ánh sáng hoặc che khuất, rồi chọn cấu hình kết hợp làm mốc đối chứng.”
- **Văn** — “Em phụ trách thiết kế PartLight v3 và v3.1 trên ResNet-34. Em đưa đặc trưng vùng vào đầu phân loại, điều chỉnh loss cục bộ ở v3.1 và đối chiếu kết quả với LAMDA tăng cường dữ liệu.”

## 8. Huấn luyện mất bao lâu? Vì sao có lần chạy Kaggle nhanh hơn?

Thời gian cộng từ epoch đầu đến epoch cuối trên Kaggle, gồm cả đánh giá định kỳ. Hai lượt ResNet-18 baseline và LAMDA mất khoảng **46 phút mỗi mô hình**. PartLight v1 mất **1 giờ 24 phút** khi làm tròn đến phút, v2 và v2.1 khoảng **1 giờ 25 phút** mỗi bản. PartLight v3 và v3.1 lần lượt mất khoảng **1 giờ 16 phút** và **1 giờ 17 phút**. Benchmark 02 gồm cả M1, M2 và v3 nên mất khoảng **3 giờ 12 phút**. Lần chạy augmentation đủ năm cấu hình mất khoảng **4 giờ 34 phút**.

Benchmark 03 bản cuối dùng lại M1/M2 cho A0/A4 và huấn luyện A1–A3. Benchmark 04 dùng lại M1/M2 để đối chứng và chỉ huấn luyện mới v3.1. Lượt chỉ nạp checkpoint để đánh giá hoặc chạy web có thời gian riêng. [Bảng thời gian và log từng model](PHAN_CONG_NHOM.md#thời-gian-huấn-luyện-trên-kaggle)
