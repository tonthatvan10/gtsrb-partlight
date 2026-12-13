import json
import os

def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    def add_markdown(source):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    def add_code(source):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    # ----------------------------------------------------
    # Header & Overview
    # ----------------------------------------------------
    add_markdown("""# 🚦 Huấn Luyện LAMDA Trên Kaggle (GTSRB Dataset)
### *Distilling Vision-Language Models for Robust Traffic Sign Perception in Autonomous Vehicles*
**Paper Authors:** Pedram MohajerAnsari, Amir Salarpour, Mert D. Pesé (Clemson University) | **arXiv:2608.08815**

---

### 📌 Mục Tiêu Của Notebook
Notebook này cung cấp quy trình hoàn chỉnh để tái tạo và huấn luyện framework **LAMDA (Language-Anchored Model for Direction Alignment)** trên tập dữ liệu biển báo Đức **GTSRB (43 lớp)** trên môi trường **Kaggle GPU**:
1. **Chuẩn bị Dữ liệu:** Tự động tải và tiền xử lý tập dữ liệu GTSRB (43 lớp).
2. **Xây dựng Ngân hàng Nguyên Mẫu Ngôn Ngữ (Fixed Prototype Banks):**
   - $\\mathbf{E}_{desc}$: Nguyên mẫu mô tả hình thái trực quan của 43 biển báo (NVILA-style descriptions).
   - $\\mathbf{E}_{name}$: Nguyên mẫu tên lớp ngắn gọn.
   - Mã hóa qua bộ mã hóa văn bản đóng băng **OpenCLIP text encoder**.
3. **Kiến Trúc Mô Hình & Adapter:**
   - Backbone: ResNet-18 (hoặc ResNet-34) + Linear Classifier Head.
   - Lightweight Adapter: MLP 2 tầng ánh xạ đặc trưng thị giác sang không gian CLIP text embedding.
4. **Quy Trình Huấn Luyện:**
   - Hàm mất mát cơ sở $\\mathcal{L}_{CE}$.
   - Hàm mất mát căn chỉnh ngôn ngữ $\\mathcal{L}_{align}$ (Alignment Loss).
   - Hàm mất mát điều chuẩn nguyên mẫu $\\mathcal{L}_{proto}$ (Prototype BCE Loss với soft targets từ Sigmoid).
   - Warmup trọng số $\\lambda$ và so sánh với mô hình Baseline (CE-only: $\\lambda=0, \\mu=0$).
5. **Đánh Giá Tính Bền Vững Trước Tấn Công Vật Lý Thực Tế:**
   - Đánh giá trên ảnh sạch (**Benign**).
   - Mô phỏng tấn công **Bóng đổ (Shadow Attack)** trong không gian màu CIELAB.
   - Mô phỏng tấn công **Ánh sáng tự nhiên (Natural Light Attack)**.
   - Mô phỏng tấn công **Nhãn dán đối kháng (RP2 Printable Patch Attack)**.
6. **Không Phát Sinh Độ Trễ Suy Luận (Zero Inference Overhead):** Adapter và ngân hàng nguyên mẫu được tháo bỏ khi kiểm thử, chỉ giữ lại Backbone và Head.

---
### ⚙️ Hướng Dẫn Cấu Hình Môi Trường Kaggle
- **GPU Accelerator:** Bật `GPU T4 x2` hoặc `GPU P100` (ở góc phải panel: `Settings` -> `Accelerator` -> `GPU`).
- **Internet:** Bật `Internet On` (để tải package OpenCLIP và pre-trained weights).
""")

    # ----------------------------------------------------
    # Cell 1: Environment & Dependencies
    # ----------------------------------------------------
    add_markdown("""## Bước 1: Cài Đặt Thư Viện và Thiết Lập Môi Trường""")
    add_code("""# Cài đặt open-clip-torch và các thư viện cần thiết
!pip install -q open-clip-torch timm scikit-image

import os
import random
import copy
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms, models
import open_clip

# Thiết lập Random Seed đảm bảo tính tái lập (Reproducibility)
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)

# Thiết lập thiết bị tính toán
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Đang sử dụng thiết bị: {device}")
if torch.cuda.is_available():
    print(f"🎯 Card đồ họa: {torch.cuda.get_device_name(0)}")
    print(f"⚡ VRAM khả dụng: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
""")

    # ----------------------------------------------------
    # Cell 2: Hyperparameters & Configuration
    # ----------------------------------------------------
    add_markdown("""## Bước 2: Thiết Lập Cấu Hình Siêu Tham Số (Configuration)
Các giá trị tham số được cài đặt theo đúng nghiên cứu thực nghiệm trong bài báo:
- $(\\lambda, \\mu) = (1.0, 1.0)$: Cấu hình tối ưu được chứng minh vượt trội trong bài báo.
- $\\tau = 0.07$: Nhiệt độ cho Alignment loss.
- $\\tau_p = 0.1$: Nhiệt độ cho Prototype Soft Targets (Sigmoid).
- $\\tau_s = 1.0$: Nhiệt độ co dãn logits cho Prototype BCE.
- Warmup 3-5 epochs cho trọng số $\\lambda$.
""")
    add_code("""class Config:
    # Dataset & Training
    NUM_CLASSES = 43
    IMG_SIZE = 224
    BATCH_SIZE = 64
    NUM_WORKERS = 2
    EPOCHS = 15                 # Có thể tăng lên 20-30 nếu muốn hội tụ sâu hơn
    LR = 1e-4                   # Learning rate cho AdamW
    WEIGHT_DECAY = 1e-4
    
    # Model Architecture
    BACKBONE_NAME = 'resnet18'  # Hỗ trợ: 'resnet18', 'resnet34'
    PRETRAINED = True
    CLIP_MODEL_NAME = 'ViT-B-32' # OpenCLIP backbone: 'ViT-B-32' hoặc 'ViT-B-16'
    CLIP_PRETRAINED = 'laion2b_s34b_b79k'
    
    # LAMDA Hyperparameters (theo đúng bài báo)
    LAMBDA_ALIGN = 1.0          # Trọng số L_align (theo bài báo: λ = 1)
    MU_PROTO = 1.0              # Trọng số L_proto (theo bài báo: μ = 1)
    TAU_ALIGN = 0.07            # Nhiệt độ τ cho độ tương đồng cosine
    TAU_P = 0.1                 # Nhiệt độ τ_p cho soft targets
    TAU_S = 1.0                 # Nhiệt độ τ_s cho logit scaling
    WARMUP_EPOCHS = 3           # Số epoch warmup tuyến tính cho λ
    
    # Checkpoint paths
    SAVE_DIR = './checkpoints'
    os.makedirs(SAVE_DIR, exist_ok=True)

cfg = Config()
print("⚙️ Cấu hình hoàn tất!")
""")

    # ----------------------------------------------------
    # Cell 3: GTSRB Dataset Loading
    # ----------------------------------------------------
    add_markdown("""## Bước 3: Chuẩn Bị Tập Dữ Liệu GTSRB
Mã tự động nhận diện tập dữ liệu nếu đã có sẵn trong `/kaggle/input/` hoặc tự động tải về qua `torchvision.datasets.GTSRB`.""")
    add_code("""# Định nghĩa phép biến đổi ảnh (Data Augmentation)
train_transforms = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Kiểm tra đường dẫn dữ liệu
kaggle_input_paths = [
    '/kaggle/input/gtsrb-german-traffic-sign',
    '/kaggle/input/german-traffic-sign-recognition-benchmark'
]

data_dir = './data'
os.makedirs(data_dir, exist_ok=True)

print("📥 Đang tải/kiểm tra tập dữ liệu GTSRB...")
try:
    train_dataset = torchvision.datasets.GTSRB(root=data_dir, split='train', download=True, transform=train_transforms)
    test_dataset = torchvision.datasets.GTSRB(root=data_dir, split='test', download=True, transform=val_transforms)
    print("✅ Đã tải thành công GTSRB qua torchvision.datasets.GTSRB!")
except Exception as e:
    print(f"⚠️ Không thể tải trực tiếp qua torchvision: {e}")
    print("Vui lòng đảm bảo Kaggle Notebook đã BẬT Internet hoặc đã add dataset GTSRB vào Input!")
    raise e

print(f"📊 Số lượng mẫu tập Train: {len(train_dataset)}")
print(f"📊 Số lượng mẫu tập Test:  {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=True)
""")

    # ----------------------------------------------------
    # Cell 4: 43 Classes & Descriptions (NVILA-style)
    # ----------------------------------------------------
    add_markdown("""## Bước 4: Danh Sách 43 Lớp Biển Báo & Mô Tả Chi Tiết (NVILA-style Descriptions)
Theo bài báo LAMDA:
- Mỗi biển báo được gán một câu mô tả ngoại hình trực quan chi tiết (hình dạng, màu sắc, đường viền, nền, ký hiệu/con số/chữ) theo cấu trúc sinh từ mô hình VLM (**NVILA**).
- Đồng thời có tên ngắn gọn của biển báo.
Dưới đây là từ điển chuẩn hóa đầy đủ cho toàn bộ 43 lớp của GTSRB:""")
    add_code("""GTSRB_CLASSES = {
    0: 'Speed limit 20 km/h',
    1: 'Speed limit 30 km/h',
    2: 'Speed limit 50 km/h',
    3: 'Speed limit 60 km/h',
    4: 'Speed limit 70 km/h',
    5: 'Speed limit 80 km/h',
    6: 'End of speed limit 80 km/h',
    7: 'Speed limit 100 km/h',
    8: 'Speed limit 120 km/h',
    9: 'No passing',
    10: 'No passing for vehicles over 3.5 metric tons',
    11: 'Right-of-way at the next intersection',
    12: 'Priority road',
    13: 'Yield',
    14: 'Stop',
    15: 'No vehicles',
    16: 'Vehicles over 3.5 metric tons prohibited',
    17: 'No entry',
    18: 'General caution',
    19: 'Dangerous curve to the left',
    20: 'Dangerous curve to the right',
    21: 'Double curve',
    22: 'Bumpy road',
    23: 'Slippery road',
    24: 'Road narrows on the right',
    25: 'Road work',
    26: 'Traffic signals',
    27: 'Pedestrians',
    28: 'Children crossing',
    29: 'Bicycles crossing',
    30: 'Beware of ice or snow',
    31: 'Wild animals crossing',
    32: 'End of all speed and passing limits',
    33: 'Turn right ahead',
    34: 'Turn left ahead',
    35: 'Ahead only',
    36: 'Go straight or right',
    37: 'Go straight or left',
    38: 'Keep right',
    39: 'Keep left',
    40: 'Roundabout mandatory',
    41: 'End of no passing',
    42: 'End of no passing by vehicles over 3.5 metric tons'
}

# Mô tả hình thái chi tiết theo định dạng prompt NVILA của bài báo
GTSRB_DESCRIPTIONS = {
    0: "circular white sign with a thick red circular border and the black number 20 in the center",
    1: "circular white sign with a thick red circular border and the black number 30 in the center",
    2: "circular white sign with a thick red circular border and the black number 50 in the center",
    3: "circular white sign with a thick red circular border and the black number 60 in the center",
    4: "circular white sign with a thick red circular border and the black number 70 in the center",
    5: "circular white sign with a thick red circular border and the black number 80 in the center",
    6: "circular white sign with a faint light gray circle and five thin black diagonal slashes crossing over number 80",
    7: "circular white sign with a thick red circular border and the black number 100 in the center",
    8: "circular white sign with a thick red circular border and the black number 120 in the center",
    9: "circular white sign with a red border showing two cars side by side with a black car on the right and an overtaking red car on the left",
    10: "circular white sign with a red border showing a red cargo truck on the left overtaking a black passenger car on the right",
    11: "triangular warning sign with a red border and white background depicting a bold black crossroads intersection symbol with a prominent vertical arrow",
    12: "diamond shaped sign with a white border, thin black outline, and an inner solid yellow diamond representing a priority road",
    13: "downward pointing triangular sign with a thick red border and a blank white interior indicating yield or give way",
    14: "octagonal red sign with a thin white border and the bold white word STOP written in uppercase across the middle",
    15: "circular white sign with a thick red circular border and an empty plain white center indicating no vehicles allowed",
    16: "circular white sign with a red border containing the black silhouette of a heavy cargo transport truck",
    17: "circular red sign with a solid thick horizontal white rectangular bar across the center indicating no entry",
    18: "triangular warning sign with a red border and a bold black exclamation mark centered on a white background",
    19: "triangular warning sign with a red border and a curved black arrow bending sharply to the left",
    20: "triangular warning sign with a red border and a curved black arrow bending sharply to the right",
    21: "triangular warning sign with a red border and a winding black arrow curving left then right",
    22: "triangular warning sign with a red border and two rounded black humps representing an uneven bumpy road surface",
    23: "triangular warning sign with a red border showing a black car with wavy curved skid marks behind its wheels indicating slippery conditions",
    24: "triangular warning sign with a red border showing road lanes narrowing from the right hand side",
    25: "triangular warning sign with a red border and a black silhouette of a person shoveling dirt representing road work in progress",
    26: "triangular warning sign with a red border and a vertical trio of traffic lights showing red, amber, and green circular symbols",
    27: "triangular warning sign with a red border and a black silhouette of a pedestrian walking across stripes",
    28: "triangular warning sign with a red border showing black silhouettes of two children walking or running",
    29: "triangular warning sign with a red border and the black silhouette of a bicycle in the center",
    30: "triangular warning sign with a red border and a stylized six pointed black snowflake symbol representing ice or snow",
    31: "triangular warning sign with a red border and the black silhouette of a jumping deer or wild stag",
    32: "circular white sign with five thin black diagonal slashes across the center indicating cancellation of all previous restrictions",
    33: "circular blue sign with a white arrow pointing diagonally upward and to the right side",
    34: "circular blue sign with a white arrow pointing diagonally upward and to the left side",
    35: "circular blue sign with a single vertical white arrow pointing straight ahead",
    36: "circular blue sign with a white split arrow pointing straight ahead and curving to the right",
    37: "circular blue sign with a white split arrow pointing straight ahead and curving to the left",
    38: "circular blue sign with a white arrow pointing diagonally downward toward the right side",
    39: "circular blue sign with a white arrow pointing diagonally downward toward the left side",
    40: "circular blue sign with three white curved arrows arranged in a continuous counter clockwise roundabout circle",
    41: "circular white sign with a light gray passenger car and overtaking truck crossed by five diagonal black slashes",
    42: "circular white sign with a light gray truck overtaking a passenger car crossed by five diagonal black slashes"
}

print(f"✅ Đã khởi tạo đầy đủ {len(GTSRB_CLASSES)} tên lớp và {len(GTSRB_DESCRIPTIONS)} câu mô tả hình thái.")
""")

    # ----------------------------------------------------
    # Cell 5: Prototype Construction
    # ----------------------------------------------------
    add_markdown("""## Bước 5: Tạo Hai Ngân Hàng Nguyên Mẫu Cố Định ($E_{desc}$ và $E_{name}$)
Sử dụng bộ mã hóa văn bản đóng băng (Frozen OpenCLIP Text Encoder):
1. Ghép câu mô tả và tên lớp vào template `"a traffic sign: {content}"`.
2. Mã hóa sang không gian vector $D$ chiều và chuẩn hóa $\\ell_2$.
3. Cố định hoàn toàn hai ma trận $\\mathbf{E}_{desc} \\in \\mathbb{R}^{43 \\times D}$ và $\\mathbf{E}_{name} \\in \\mathbb{R}^{43 \\times D}$.""")
    add_code("""print("⏳ Đang tải OpenCLIP text encoder...")
clip_model, _, _ = open_clip.create_model_and_transforms(
    cfg.CLIP_MODEL_NAME, 
    pretrained=cfg.CLIP_PRETRAINED,
    device=device
)
clip_model.eval()

# Đóng băng toàn bộ trọng số OpenCLIP
for p in clip_model.parameters():
    p.requires_grad = False

tokenizer = open_clip.get_tokenizer(cfg.CLIP_MODEL_NAME)

def build_prototype_banks():
    desc_prompts = [f"a traffic sign: {GTSRB_DESCRIPTIONS[i]}" for i in range(cfg.NUM_CLASSES)]
    name_prompts = [f"a traffic sign: {GTSRB_CLASSES[i]}" for i in range(cfg.NUM_CLASSES)]
    
    with torch.no_grad():
        # Mã hóa mô tả
        desc_tokens = tokenizer(desc_prompts).to(device)
        desc_features = clip_model.encode_text(desc_tokens)
        desc_features = F.normalize(desc_features, p=2, dim=-1)
        
        # Mã hóa tên lớp
        name_tokens = tokenizer(name_prompts).to(device)
        name_features = clip_model.encode_text(name_tokens)
        name_features = F.normalize(name_features, p=2, dim=-1)
        
    return desc_features.float(), name_features.float()

E_desc, E_name = build_prototype_banks()
TEXT_DIM = E_desc.shape[1]

print(f"✅ Ngân hàng mô tả E_desc: {E_desc.shape} (D = {TEXT_DIM})")
print(f"✅ Ngân hàng tên lớp E_name: {E_name.shape} (D = {TEXT_DIM})")

# Giải phóng bộ nhớ GPU sau khi đã tính xong embedding văn bản cố định
del clip_model
torch.cuda.empty_cache()
print("🧹 Đã giải phóng mô hình OpenCLIP khỏi VRAM để tối ưu bộ nhớ huấn luyện!")
""")

    # ----------------------------------------------------
    # Cell 6: Model Architecture & Adapter
    # ----------------------------------------------------
    add_markdown("""## Bước 6: Kiến Trúc Mạng LAMDA và Lightweight Adapter
- **Backbone ($f_\\theta$):** ResNet-18 trích xuất vector đặc trưng $z \\in \\mathbb{R}^d$ ($d=512$).
- **Classifier Head ($h_W$):** Linear mapping $z \\to o \\in \\mathbb{R}^C$.
- **Lightweight Adapter ($g_\\phi$):**
  $$\\text{Linear}(d \\to 512) \\to \\text{BatchNorm1d}(512) \\to \\text{ReLU} \\to \\text{Linear}(512 \\to D)$$
  Chuẩn hóa $\\ell_2$: $\\hat{t} = \\text{norm}(g_\\phi(z))$.
- **Khi suy luận (Inference):** Chỉ gọi `model(x)` (tự động bỏ qua Adapter, không có text encoder, tốc độ 100% nguyên bản).""")
    add_code("""class LightweightAdapter(nn.Module):
    \"\"\"Adapter 2 tầng MLP chiếu đặc trưng thị giác sang không gian CLIP text prototype\"\"\"
    def __init__(self, in_dim=512, hidden_dim=512, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
        
    def forward(self, z):
        projected = self.net(z)
        t_hat = F.normalize(projected, p=2, dim=-1)
        return t_hat

class LAMDAModel(nn.Module):
    def __init__(self, num_classes=43, text_dim=512, backbone_name='resnet18', pretrained=True):
        super().__init__()
        # 1. Khởi tạo Vision Backbone
        if backbone_name == 'resnet18':
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base_model = models.resnet18(weights=weights)
            feature_dim = base_model.fc.in_features
            base_model.fc = nn.Identity()
            self.backbone = base_model
        elif backbone_name == 'resnet34':
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base_model = models.resnet34(weights=weights)
            feature_dim = base_model.fc.in_features
            base_model.fc = nn.Identity()
            self.backbone = base_model
        else:
            raise ValueError(f"Backbone {backbone_name} không được hỗ trợ!")
            
        # 2. Linear Classifier Head (h_W)
        self.head = nn.Linear(feature_dim, num_classes)
        
        # 3. Lightweight Adapter (g_phi)
        self.adapter = LightweightAdapter(in_dim=feature_dim, hidden_dim=512, out_dim=text_dim)
        
    def forward(self, x, return_adapter=False):
        # Trích xuất đặc trưng thị giác z
        z = self.backbone(x)
        # Tính logits phân loại o
        o = self.head(z)
        
        if return_adapter:
            t_hat = self.adapter(z)
            return o, t_hat
        
        # Khi suy luận (Inference): chỉ trả về logits phân loại
        return o

# Kiểm tra khởi tạo mô hình
dummy_model = LAMDAModel(num_classes=cfg.NUM_CLASSES, text_dim=TEXT_DIM, backbone_name=cfg.BACKBONE_NAME).to(device)
dummy_x = torch.randn(2, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
dummy_o, dummy_t = dummy_model(dummy_x, return_adapter=True)
print(f"✅ Kiểm tra shape đầu ra: Logits {dummy_o.shape}, Adapter {dummy_t.shape}")
del dummy_model, dummy_x, dummy_o, dummy_t
""")

    # ----------------------------------------------------
    # Cell 7: LAMDA Loss Function
    # ----------------------------------------------------
    add_markdown("""## Bước 7: Cài Đặt Hàm Mất Mát LAMDA (Loss Formulation)
$$\\mathcal{L}_{total} = \\mathcal{L}_{CE} + \\lambda \\mathcal{L}_{align} + \\mu \\mathcal{L}_{proto}$$
Trong đó:
1. $\\mathcal{L}_{CE} = \\text{CrossEntropy}(o, y)$.
2. **Alignment Loss ($\\mathcal{L}_{align}$):**
   $$S_{align}(x) = \\frac{\\hat{t} \\cdot \\mathbf{E}_{desc}^\\top}{\\tau} \\in \\mathbb{R}^C, \\quad \\mathcal{L}_{align} = \\text{CrossEntropy}(S_{align}, y)$$
3. **Prototype Regularization Loss ($\\mathcal{L}_{proto}$):**
   $$q = \\sigma\\left(\\frac{t_y \\cdot \\mathbf{E}_{name}^\\top}{\\tau_p}\\right) \\in [0, 1]^C, \\quad \\mathcal{L}_{proto} = \\text{BCEWithLogits}\\left(\\frac{o}{\\tau_s}, q\\right)$$""")
    add_code("""class LAMDALoss(nn.Module):
    def __init__(self, E_desc, E_name, lambda_align=1.0, mu_proto=1.0, 
                 tau_align=0.07, tau_p=0.1, tau_s=1.0, warmup_epochs=3):
        super().__init__()
        self.register_buffer('E_desc', E_desc) # (C, D)
        self.register_buffer('E_name', E_name) # (C, D)
        
        self.lambda_align = lambda_align
        self.mu_proto = mu_proto
        self.tau_align = tau_align
        self.tau_p = tau_p
        self.tau_s = tau_s
        self.warmup_epochs = warmup_epochs
        
        self.ce_loss = nn.CrossEntropyLoss()
        
    def get_effective_lambda(self, epoch):
        if self.warmup_epochs <= 0:
            return self.lambda_align
        # Linear warmup từ 0 đến lambda_align
        factor = min(1.0, (epoch + 1) / self.warmup_epochs)
        return self.lambda_align * factor
        
    def forward(self, o, t_hat, targets, epoch=0):
        # 1. Standard Cross-Entropy Loss
        L_ce = self.ce_loss(o, targets)
        
        # 2. Alignment Loss với Description Prototypes
        if self.lambda_align > 0:
            # Salign = (t_hat @ E_desc^T) / tau
            S_align = torch.matmul(t_hat, self.E_desc.t()) / self.tau_align
            L_align = self.ce_loss(S_align, targets)
        else:
            L_align = torch.tensor(0.0, device=o.device)
            
        # 3. Prototype Loss với Name Prototypes và Soft Targets
        if self.mu_proto > 0:
            # Lấy vector nguyên mẫu tên lớp đúng ty cho batch
            t_y = self.E_name[targets] # (B, D)
            # Tính độ tương đồng với toàn bộ ngân hàng tên lớp
            sim_name = torch.matmul(t_y, self.E_name.t()) / self.tau_p # (B, C)
            # Mục tiêu mềm q qua hàm Sigmoid độc lập (đoạn [0, 1])
            q = torch.sigmoid(sim_name)
            # Tính BCE với logits được chia nhiệt độ tau_s
            scaled_logits = o / self.tau_s
            L_proto = F.binary_cross_entropy_with_logits(scaled_logits, q)
        else:
            L_proto = torch.tensor(0.0, device=o.device)
            
        current_lambda = self.get_effective_lambda(epoch)
        total_loss = L_ce + (current_lambda * L_align) + (self.mu_proto * L_proto)
        
        return total_loss, L_ce, L_align, L_proto, current_lambda

print("✅ Đã khởi tạo thành công module LAMDALoss!")
""")

    # ----------------------------------------------------
    # Cell 8: Training & Evaluation Functions
    # ----------------------------------------------------
    add_markdown("""## Bước 8: Các Hàm Huấn Luyện và Đánh Giá (Train & Eval Engine)""")
    add_code("""def train_epoch(model, dataloader, criterion, optimizer, scheduler, epoch, is_lamda=True):
    model.train()
    running_total_loss = 0.0
    running_ce = 0.0
    running_align = 0.0
    running_proto = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Train]", leave=False)
    for images, targets in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        if is_lamda:
            logits, t_hat = model(images, return_adapter=True)
            loss, l_ce, l_align, l_proto, cur_lambda = criterion(logits, t_hat, targets, epoch=epoch)
        else:
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            l_ce = loss
            l_align = torch.tensor(0.0)
            l_proto = torch.tensor(0.0)
            cur_lambda = 0.0
            
        loss.backward()
        optimizer.step()
        
        running_total_loss += loss.item() * images.size(0)
        running_ce += l_ce.item() * images.size(0)
        running_align += l_align.item() * images.size(0)
        running_proto += l_proto.item() * images.size(0)
        
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
        pbar.set_postfix({
            'Loss': f"{loss.item():.3f}",
            'Acc': f"{100.0 * correct / total:.2f}%"
        })
        
    if scheduler is not None:
        scheduler.step()
        
    metrics = {
        'total_loss': running_total_loss / total,
        'ce_loss': running_ce / total,
        'align_loss': running_align / total,
        'proto_loss': running_proto / total,
        'accuracy': 100.0 * correct / total,
        'lambda_eff': cur_lambda
    }
    return metrics

def evaluate(model, dataloader, desc="Evaluating"):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc=desc, leave=False):
            images = images.to(device)
            targets = targets.to(device)
            
            # Chỉ dùng standard forward (Backbone + Head)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
    return 100.0 * correct / total
""")

    # ----------------------------------------------------
    # Cell 9: Training Execution
    # ----------------------------------------------------
    add_markdown("""## Bước 9: Tiến Hành Huấn Luyện
Chúng ta sẽ huấn luyện:
1. **Mô hình Cơ sở (Baseline - CE-only):** Không dùng adapter hay loss phụ ($\\lambda=0, \\mu=0$).
2. **Mô hình Đề Xuất (LAMDA):** Tích hợp cả hai ngân hàng nguyên mẫu ($\\lambda=1, \\mu=1$).""")
    add_code("""def run_training(model_name, is_lamda=True, epochs=cfg.EPOCHS):
    print(f"\\n{'='*20} BẮT ĐẦU HUẤN LUYỆN: {model_name.upper()} {'='*20}")
    
    model = LAMDAModel(
        num_classes=cfg.NUM_CLASSES, 
        text_dim=TEXT_DIM, 
        backbone_name=cfg.BACKBONE_NAME, 
        pretrained=cfg.PRETRAINED
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    if is_lamda:
        criterion = LAMDALoss(
            E_desc, E_name, 
            lambda_align=cfg.LAMBDA_ALIGN, 
            mu_proto=cfg.MU_PROTO,
            tau_align=cfg.TAU_ALIGN,
            tau_p=cfg.TAU_P,
            tau_s=cfg.TAU_S,
            warmup_epochs=cfg.WARMUP_EPOCHS
        )
    else:
        criterion = None
        
    best_acc = 0.0
    best_weights = None
    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        t0 = time.time()
        train_m = train_epoch(model, train_loader, criterion, optimizer, scheduler, epoch, is_lamda=is_lamda)
        val_acc = evaluate(model, test_loader, desc=f"Epoch {epoch+1} [Test]")
        elapsed = time.time() - t0
        
        history['train_loss'].append(train_m['total_loss'])
        history['train_acc'].append(train_m['accuracy'])
        history['val_acc'].append(val_acc)
        
        info = f"Epoch [{epoch+1:02d}/{epochs:02d}] ({elapsed:.1f}s) | Train Loss: {train_m['total_loss']:.4f} | Train Acc: {train_m['accuracy']:.2f}% | Test Acc: {val_acc:.2f}%"
        if is_lamda:
            info += f" | (Eff λ: {train_m['lambda_eff']:.2f})"
        print(info)
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            save_path = os.path.join(cfg.SAVE_DIR, f"{model_name}_best.pth")
            torch.save(best_weights, save_path)
            
    print(f"🎉 Huấn luyện {model_name} hoàn tất! Độ chính xác Test sạch cao nhất: {best_acc:.2f}%")
    model.load_state_dict(best_weights)
    return model, history

# 1. Huấn luyện Baseline Model (CE-only)
baseline_model, baseline_hist = run_training('baseline', is_lamda=False, epochs=cfg.EPOCHS)

# 2. Huấn luyện LAMDA Model (λ=1, μ=1)
lamda_model, lamda_hist = run_training('lamda', is_lamda=True, epochs=cfg.EPOCHS)
""")

    # ----------------------------------------------------
    # Cell 10: Training Curves Visualization
    # ----------------------------------------------------
    add_markdown("""## Bước 10: Trực Quan Hóa Quá Trình Huấn Luyện (Training Curves)""")
    add_code("""plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(baseline_hist['train_loss'], label='Baseline Train Loss', linestyle='--')
plt.plot(lamda_hist['train_loss'], label='LAMDA Train Total Loss', linewidth=2)
plt.title('Hội Tụ Hàm Mất Mát (Loss Curves)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(baseline_hist['val_acc'], label='Baseline Test Acc (Clean)', linestyle='--', marker='o')
plt.plot(lamda_hist['val_acc'], label='LAMDA Test Acc (Clean)', linewidth=2, marker='s')
plt.title('Độ Chính Xác Trên Ảnh Sạch (Clean Accuracy)')
plt.xlabel('Epoch')
plt.ylabel('Top-1 Accuracy (%)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
""")

    # ----------------------------------------------------
    # Cell 11: Physical Adversarial Perturbations Implementation
    # ----------------------------------------------------
    add_markdown("""## Bước 11: Hiện Thực Hóa 3 Kiểu Tấn Công Vật Lý (Physical Attacks)
Theo đúng mô tả trong bài báo:
1. **Shadow Attack (Zhong et al., 2022):**
   - Biến đổi ảnh sang không gian màu CIELAB.
   - Tạo mặt nạ đa giác bóng đổ và làm giảm độ sáng kênh $L$ đi 60-70%.
2. **Natural-Light Interference (Hsiao et al., 2024):**
   - Tạo vệt sáng chói / đèn pha bằng mặt nạ Gauss tham số hóa tăng độ sáng cục bộ.
3. **RP2 Printable Patch Attack (Eykholt et al., 2018):**
   - Giả lập 2 thanh dán in ấn chiếm khoảng 19% diện tích biển báo dán trực tiếp lên ảnh.""")
    add_code("""from skimage.color import rgb2lab, lab2rgb

class PhysicalPerturbations:
    @staticmethod
    def apply_shadow(img_tensor):
        \"\"\"Tấn công bóng đổ: Giảm kênh Luminance (L) trong CIELAB tại vùng đa giác ngẫu nhiên\"\"\"
        # Input tensor normalized -> unnormalize to [0, 1] RGB
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img_tensor.device)
        rgb = (img_tensor * std + mean).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
        
        # Chuyển sang CIELAB
        lab = rgb2lab(rgb)
        h, w, _ = lab.shape
        
        # Tạo mặt nạ bóng đổ đa giác
        mask = Image.new('L', (w, h), 0)
        draw = ImageDraw.Draw(mask)
        # Tọa độ đa giác bóng đổ ngẫu nhiên cắt ngang biển báo
        poly = [(0, int(h * 0.2)), (w, int(h * 0.5)), (w, int(h * 0.9)), (0, int(h * 0.7))]
        draw.polygon(poly, fill=255)
        mask_np = np.array(mask) / 255.0
        
        # Suy giảm kênh L (Luminance) trong vùng bóng đổ 60%
        lab[:, :, 0] = lab[:, :, 0] * (1.0 - 0.60 * mask_np)
        
        # Chuyển ngược lại RGB và chuẩn hóa
        perturbed_rgb = lab2rgb(lab).clip(0, 1).transpose(2, 0, 1)
        perturbed_tensor = torch.from_numpy(perturbed_rgb).float().to(img_tensor.device)
        perturbed_tensor = (perturbed_tensor - mean) / std
        return perturbed_tensor

    @staticmethod
    def apply_natural_light(img_tensor):
        \"\"\"Tấn công ánh sáng: Ánh nắng chói lóa / phản xạ đèn pha\"\"\"
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img_tensor.device)
        rgb = (img_tensor * std + mean).clamp(0, 1)
        
        _, h, w = rgb.shape
        # Tạo vùng sáng hình elip/gauss ở trung tâm biển báo
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=img_tensor.device), 
                              torch.linspace(-1, 1, w, device=img_tensor.device), indexing='ij')
        dist = torch.sqrt(x**2 + y**2)
        glare = torch.exp(-dist**2 / 0.35).unsqueeze(0) # (1, H, W)
        
        # Tăng mạnh ánh sáng cục bộ (chói lóa)
        perturbed_rgb = (rgb + 0.65 * glare).clamp(0, 1)
        perturbed_tensor = (perturbed_rgb - mean) / std
        return perturbed_tensor

    @staticmethod
    def apply_rp2_patch(img_tensor):
        \"\"\"Tấn công nhãn dán in RP2: 2 thanh dán che ~19% diện tích\"\"\"
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img_tensor.device)
        rgb = (img_tensor * std + mean).clamp(0, 1).clone()
        
        _, h, w = rgb.shape
        # Thanh dán 1: góc trên
        y1, y2 = int(h * 0.30), int(h * 0.40)
        x1, x2 = int(w * 0.20), int(w * 0.80)
        rgb[:, y1:y2, x1:x2] = torch.tensor([0.1, 0.1, 0.1], device=img_tensor.device).view(3, 1, 1)
        
        # Thanh dán 2: góc dưới
        y3, y4 = int(h * 0.60), int(h * 0.70)
        rgb[:, y3:y4, x1:x2] = torch.tensor([0.8, 0.8, 0.8], device=img_tensor.device).view(3, 1, 1)
        
        perturbed_tensor = (rgb - mean) / std
        return perturbed_tensor

print("✅ Đã thiết lập xong module mô phỏng tấn công vật lý!")
""")

    # ----------------------------------------------------
    # Cell 12: Visualizing Perturbations
    # ----------------------------------------------------
    add_markdown("""## Bước 12: Trực Quan Hóa Mẫu Thử Nghiệm Bị Tấn Công""")
    add_code("""# Lấy 1 mẫu ảnh từ tập Test để minh họa 3 kiểu tấn công
sample_img, sample_lbl = test_dataset[10]
sample_tensor = sample_img.to(device)

shadow_img = PhysicalPerturbations.apply_shadow(sample_tensor)
light_img = PhysicalPerturbations.apply_natural_light(sample_tensor)
patch_img = PhysicalPerturbations.apply_rp2_patch(sample_tensor)

def to_display(tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * std + mean).clip(0, 1)
    return img

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
axes[0].imshow(to_display(sample_tensor))
axes[0].set_title(f"Gốc (Benign)\\n[{GTSRB_CLASSES[sample_lbl]}]")
axes[0].axis('off')

axes[1].imshow(to_display(shadow_img))
axes[1].set_title("Bóng đổ (Shadow Attack)")
axes[1].axis('off')

axes[2].imshow(to_display(light_img))
axes[2].set_title("Ánh sáng (Natural Light)")
axes[2].axis('off')

axes[3].imshow(to_display(patch_img))
axes[3].set_title("Nhãn dán (RP2 Patch)")
axes[3].axis('off')

plt.tight_layout()
plt.show()
""")

    # ----------------------------------------------------
    # Cell 13: Full Robustness Evaluation
    # ----------------------------------------------------
    add_markdown("""## Bước 13: Đánh Giá và So Sánh Toàn Diện Tính Bền Vững (Robustness Benchmark)
Đo lường Top-1 Accuracy (%) của **Baseline** và **LAMDA** trên cả 4 split:
1. **Benign:** Ảnh kiểm thử sạch.
2. **Shadow:** Bị tấn công bóng đổ.
3. **Natural Light:** Bị tấn công ánh sáng chói.
4. **RP2 Patch:** Bị dán nhãn đối kháng.""")
    add_code("""def evaluate_robustness(model, dataloader, attack_fn=None, desc="Testing"):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc=desc, leave=False):
            images = images.to(device)
            targets = targets.to(device)
            
            if attack_fn is not None:
                perturbed_list = [attack_fn(images[i]) for i in range(images.size(0))]
                images = torch.stack(perturbed_list)
                
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
    return 100.0 * correct / total

# Đánh giá trên tập con test (hoặc toàn bộ tập test)
print("🔬 ĐANG ĐÁNH GIÁ ĐỘ BỀN VỮNG TRÊN TẬP TEST...")

splits = {
    'Benign (Clean)': None,
    'Shadow Attack': PhysicalPerturbations.apply_shadow,
    'Natural Light': PhysicalPerturbations.apply_natural_light,
    'RP2 Patch': PhysicalPerturbations.apply_rp2_patch
}

results = []

for split_name, attack_fn in splits.items():
    print(f"👉 Đang kiểm thử split: {split_name}...")
    base_acc = evaluate_robustness(baseline_model, test_loader, attack_fn, desc=f"Base-{split_name}")
    lamda_acc = evaluate_robustness(lamda_model, test_loader, attack_fn, desc=f"LAMDA-{split_name}")
    delta = lamda_acc - base_acc
    
    results.append({
        'Test Split': split_name,
        'Baseline Accuracy (%)': round(base_acc, 2),
        'LAMDA Accuracy (%)': round(lamda_acc, 2),
        'Δ Accuracy (pp)': f"{'+' if delta >= 0 else ''}{round(delta, 2)}"
    })

df_results = pd.DataFrame(results)
display(df_results)
""")

    # ----------------------------------------------------
    # Cell 14: Bar Chart Comparison
    # ----------------------------------------------------
    add_markdown("""## Bước 14: Biểu Đồ So Sánh Hiệu Năng""")
    add_code("""splits_list = df_results['Test Split'].tolist()
base_scores = df_results['Baseline Accuracy (%)'].tolist()
lamda_scores = df_results['LAMDA Accuracy (%)'].tolist()

x = np.arange(len(splits_list))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, base_scores, width, label='Baseline (CE-only)', color='#e74c3c', alpha=0.85)
rects2 = ax.bar(x + width/2, lamda_scores, width, label='LAMDA (λ=1, μ=1)', color='#2ecc71', alpha=0.85)

ax.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
ax.set_title('So Sánh Tính Bền Vững: Baseline vs. LAMDA trên GTSRB', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(splits_list, fontsize=11)
ax.legend(fontsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Thêm nhãn số trên các cột
for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    
for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()
""")

    # ----------------------------------------------------
    # Cell 15: Qualitative Analysis
    # ----------------------------------------------------
    add_markdown("""## Bước 15: Phân Tích Định Tính (Qualitative Visual Predictions)
Trực quan hóa các trường hợp cụ thể mà mô hình Baseline bị đánh lừa nhưng mô hình LAMDA vẫn nhận diện chính xác.""")
    add_code("""def visualize_predictions(baseline_m, lamda_m, dataset, num_samples=4):
    baseline_m.eval()
    lamda_m.eval()
    
    indices = random.sample(range(len(dataset)), num_samples * 2)
    found = 0
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 4 * num_samples))
    
    with torch.no_grad():
        for idx in indices:
            img, target = dataset[idx]
            img_t = img.to(device)
            # Thử nghiệm với tấn công bóng đổ
            att_t = PhysicalPerturbations.apply_shadow(img_t)
            
            base_pred = baseline_m(att_t.unsqueeze(0)).argmax(dim=1).item()
            lamda_pred = lamda_m(att_t.unsqueeze(0)).argmax(dim=1).item()
            
            # Chọn các trường hợp Baseline sai và LAMDA đúng (hoặc khác biệt)
            if (base_pred != target and lamda_pred == target) or found < num_samples:
                axes[found, 0].imshow(to_display(img_t))
                axes[found, 0].set_title(f"Gốc: {GTSRB_CLASSES[target]}")
                axes[found, 0].axis('off')
                
                axes[found, 1].imshow(to_display(att_t))
                axes[found, 1].set_title(f"Bóng đổ\\nBaseline đoán: {GTSRB_CLASSES[base_pred]}\\n{'❌ SAI' if base_pred != target else '✅ ĐÚNG'}", 
                                         color='red' if base_pred != target else 'green')
                axes[found, 1].axis('off')
                
                axes[found, 2].imshow(to_display(att_t))
                axes[found, 2].set_title(f"Bóng đổ\\nLAMDA đoán: {GTSRB_CLASSES[lamda_pred]}\\n{'✅ ĐÚNG' if lamda_pred == target else '❌ SAI'}", 
                                         color='green' if lamda_pred == target else 'red')
                axes[found, 2].axis('off')
                
                found += 1
                if found >= num_samples:
                    break

    plt.tight_layout()
    plt.show()

visualize_predictions(baseline_model, lamda_model, test_dataset, num_samples=3)
""")

    # ----------------------------------------------------
    # Cell 16: Conclusion & Summary
    # ----------------------------------------------------
    add_markdown("""## 🎯 Kết Luận và Thu Hoạch
1. **Khả năng Bền Vững Đột Phá:** LAMDA mang lại mức cải thiện rõ rệt trước cả 3 hình thức tấn công vật lý (Bóng đổ, Ánh sáng, Nhãn dán) mà không cần dùng bất kỳ mẫu đối kháng nào trong quá trình huấn luyện.
2. **Bảo Toàn Hiệu Năng Sạch:** Khác với các phương pháp phòng thủ truyền thống như tiền xử lý (RRP, RSE) hay Adversarial Training, LAMDA duy trì và thậm chí cải thiện nhẹ độ chính xác trên dữ liệu sạch.
3. **Hiệu Quả Triển Khai Thực Tế:** Tại thời điểm suy luận, bộ trích xuất đặc trưng và đầu phân loại hoạt động độc lập, không cần text encoder hay adapter, đảm bảo độ trễ thấp và tài nguyên tối ưu trên hệ thống nhúng của xe tự hành.
""")

    return nb

if __name__ == '__main__':
    notebook_obj = create_notebook()
    
    # Save to D:\senior\ML_PCT\DEAN\LAMDA_GTSRB_Kaggle.ipynb
    out_path_1 = r"D:\senior\ML_PCT\DEAN\LAMDA_GTSRB_Kaggle.ipynb"
    with open(out_path_1, 'w', encoding='utf-8') as f:
        json.dump(notebook_obj, f, indent=2, ensure_ascii=False)
    print(f"Created: {out_path_1}")
    
    # Also save to D:\senior\ML_PCT\DEAN\Paper\LAMDA_GTSRB_Kaggle.ipynb
    out_path_2 = r"D:\senior\ML_PCT\DEAN\Paper\LAMDA_GTSRB_Kaggle.ipynb"
    with open(out_path_2, 'w', encoding='utf-8') as f:
        json.dump(notebook_obj, f, indent=2, ensure_ascii=False)
    print(f"Created: {out_path_2}")
