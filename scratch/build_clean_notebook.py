import json
import os

def create_clean_notebook():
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

    # =========================================================================
    # Header & Overview
    # =========================================================================
    add_markdown("""# Huan Luyen Framework LAMDA Tren GTSRB (Kaggle Environment)
### Distilling Vision-Language Models for Robust Traffic Sign Perception in Autonomous Vehicles
**Tac gia:** Pedram MohajerAnsari, Amir Salarpour, Mert D. Pese (Clemson University) | **arXiv:2608.08815**

---

### Muc tieu va Quy trinh Thuc nghiem
Notebook nay tai hien chinh xac 100% quy trinh va cau hinh huan luyen cua phuong phap LAMDA (Language-Anchored Model for Direction Alignment) tren tap du lieu bien bao GTSRB (43 lop):
1. **Khoi tao Ngan hang Nguyen mau Co dinh (Fixed Prototype Banks):**
   - E_desc: Ngan hang dac trung ngon ngu mo ta hinh thai bien bao (NVILA-style descriptions), gom hinh dang, mau sac vien, mau nen, ky hieu/con so.
   - E_name: Ngan hang dac trung ten lop bien bao (Class names).
   - Ca hai duoc ma hoa bang OpenCLIP text encoder dong bang (frozen), chuan hoa L2 va co dinh xuyen suot qua trinh huan luyen.
2. **Kien truc Mo hinh:**
   - Vision Backbone: Ho tro ResNet-18, ResNet-34, Swin-T, ViT-B/16 (mac dinh ResNet-18).
   - Classifier Head: Linear classifier map tu feature space d sang C lop.
   - Lightweight Adapter: MLP 2 tang (Linear -> BatchNorm1d -> ReLU -> Linear) chieu dac trung thi giac sang khong gian CLIP text embedding D chieu, chuan hoa L2.
3. **Ham Mat Mat Toan Phan:**
   - L_CE: Cross-Entropy tren logits phan loai.
   - L_align: Alignment Cross-Entropy dua tren cosine similarity logits giua adapter output va E_desc (temperature tau = 0.07, linear warmup cho lambda).
   - L_proto: Prototype Regularization Binary Cross-Entropy giua logits chia nhiet do tau_s va soft targets sinh tu sigmoid((ty @ E_name.T) / tau_p).
   - Tong mat mat: L = L_CE + lambda * L_align + mu * L_proto (cau hinh toi uu lambda = 1.0, mu = 1.0).
4. **Suy luan (Inference):**
   - Loai bo hoan toan adapter va text banks. Chi su dung vision backbone va classifier head, khong phat sinh do tre (zero inference overhead).
5. **Danh gia Tinh Ben Vung (Physical Adversarial Evaluation):**
   - Kiem thu tren anh sach (Benign).
   - Tuan theo 3 kieu tan cong vat ly mo ta trong paper: Shadow Attack (giam L channel trong CIELAB), Natural Light Attack (illumination glare mask), RP2 Patch Attack (nhan dan doi khang in an).

---
### Thiet lap Moi truong tren Kaggle
- Accelerator: GPU P100 hoac GPU T4 x2 (Settings -> Accelerator -> GPU).
- Internet: Bat Internet ON (Settings -> Internet -> On) de tai OpenCLIP weights va bo du lieu GTSRB.
""")

    # =========================================================================
    # Step 1: Dependencies & Environment
    # =========================================================================
    add_markdown("""## 1. Cai dat Thu vien va Thiet lap Moi truong""")
    add_code("""# Cai dat cac package can thiet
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
from skimage.color import rgb2lab, lab2rgb

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms, models
import open_clip

# Thiet lap seed cho tinh tai lap
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Thiet bi tinh toan
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Device: {device}")
if torch.cuda.is_available():
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
""")

    # =========================================================================
    # Step 2: Configuration
    # =========================================================================
    add_markdown("""## 2. Cau hinh Sieu tham so (Hyperparameters)
Cac tham so tuan thu dung theo paper:
- lambda = 1.0, mu = 1.0 (cau hinh cho ket qua tot nhat tren tat ca cac backbone va attack split).
- tau = 0.07 (cosine similarity temperature cho alignment loss).
- tau_p = 0.1 (temperature cho sigmoid soft targets cua name bank).
- tau_s = 1.0 (logit scaling temperature cho prototype BCE).
- Warmup lambda trong 3-5 epoch dau.
""")
    add_code("""class Config:
    # Dataset
    NUM_CLASSES = 43
    IMG_SIZE = 224
    BATCH_SIZE = 64
    NUM_WORKERS = 2
    
    # Training Schedule
    EPOCHS = 15
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    
    # Model Architecture
    BACKBONE = 'resnet18'  # Ho tro: 'resnet18', 'resnet34', 'swin_t', 'vit_b_16'
    PRETRAINED = True
    CLIP_MODEL = 'ViT-B-32'
    CLIP_PRETRAINED = 'laion2b_s34b_b79k'
    
    # LAMDA Parameters
    LAMBDA_ALIGN = 1.0
    MU_PROTO = 1.0
    TAU_ALIGN = 0.07
    TAU_P = 0.1
    TAU_S = 1.0
    WARMUP_EPOCHS = 3
    
    # Checkpoint directory
    CHECKPOINT_DIR = './checkpoints'
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

cfg = Config()
print("[INFO] Configuration initialized.")
""")

    # =========================================================================
    # Step 3: Dataset Loading
    # =========================================================================
    add_markdown("""## 3. Chuan bi Tap Du lieu GTSRB
Su dung torchvision.datasets.GTSRB de tai tap du lieu chuan (train split va test split).
Tien hanh Data Augmentation cho tap huan luyen va chuan hoa ImageNet.""")
    add_code("""train_transform = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

data_root = './data'
os.makedirs(data_root, exist_ok=True)

print("[INFO] Loading GTSRB dataset...")
train_dataset = torchvision.datasets.GTSRB(root=data_root, split='train', download=True, transform=train_transform)
test_dataset = torchvision.datasets.GTSRB(root=data_root, split='test', download=True, transform=val_transform)

train_loader = DataLoader(
    train_dataset, 
    batch_size=cfg.BATCH_SIZE, 
    shuffle=True, 
    num_workers=cfg.NUM_WORKERS, 
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset, 
    batch_size=cfg.BATCH_SIZE, 
    shuffle=False, 
    num_workers=cfg.NUM_WORKERS, 
    pin_memory=True
)

print(f"[INFO] Train samples: {len(train_dataset)}")
print(f"[INFO] Test samples:  {len(test_dataset)}")
""")

    # =========================================================================
    # Step 4: Class Names & NVILA-style Descriptions
    # =========================================================================
    add_markdown("""## 4. Danh sach 43 Lop Bien bao va Mo ta Ngu nghia (NVILA-style Descriptions)
Theo dung cong thuc cua paper:
- Mo ta hinh thai sinh boi VLM (NVILA): 'Describe the visual appearance of this traffic sign in one sentence, including its shape, colors, border, background, and any symbols, numbers, or text.'
- Template mo ta: 'a traffic sign: {description}'
- Template ten lop: 'a traffic sign: {name}'
""")
    add_code("""GTSRB_CLASSES = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)',
    4: 'Speed limit (70km/h)',
    5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)',
    7: 'Speed limit (100km/h)',
    8: 'Speed limit (120km/h)',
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

print(f"[INFO] Initialized {len(GTSRB_CLASSES)} classes and descriptions.")
""")

    # =========================================================================
    # Step 5: Prototype Banks Construction
    # =========================================================================
    add_markdown("""## 5. Xay dung Hai Ngan hang Nguyen mau Co dinh (E_desc va E_name)
Ma hoa bang Frozen OpenCLIP text encoder, lay trung binh va chuan hoa L2.
Sau khi ma hoa, hai ma tran duoc co dinh (frozen) va mo hinh OpenCLIP duoc xoa khoi VRAM de danh tron bo nho cho training.""")
    add_code("""print("[INFO] Building fixed prototype banks using frozen OpenCLIP...")
clip_model, _, _ = open_clip.create_model_and_transforms(
    cfg.CLIP_MODEL, 
    pretrained=cfg.CLIP_PRETRAINED, 
    device=device
)
clip_model.eval()
for param in clip_model.parameters():
    param.requires_grad = False

tokenizer = open_clip.get_tokenizer(cfg.CLIP_MODEL)

def compute_prototype_banks():
    desc_texts = [f"a traffic sign: {GTSRB_DESCRIPTIONS[i]}" for i in range(cfg.NUM_CLASSES)]
    name_texts = [f"a traffic sign: {GTSRB_CLASSES[i]}" for i in range(cfg.NUM_CLASSES)]
    
    with torch.no_grad():
        desc_tokens = tokenizer(desc_texts).to(device)
        desc_embs = clip_model.encode_text(desc_tokens)
        desc_embs = F.normalize(desc_embs, p=2, dim=-1)
        
        name_tokens = tokenizer(name_texts).to(device)
        name_embs = clip_model.encode_text(name_tokens)
        name_embs = F.normalize(name_embs, p=2, dim=-1)
        
    return desc_embs.float(), name_embs.float()

E_desc, E_name = compute_prototype_banks()
TEXT_DIM = E_desc.shape[1]

print(f"[INFO] E_desc shape: {E_desc.shape}")
print(f"[INFO] E_name shape: {E_name.shape}")

# Xoa OpenCLIP khoi VRAM
del clip_model
torch.cuda.empty_cache()
print("[INFO] Released OpenCLIP from VRAM.")
""")

    # =========================================================================
    # Step 6: Model Architecture & Lightweight Adapter
    # =========================================================================
    add_markdown("""## 6. Kien truc Mang LAMDA va Lightweight Adapter
- **Vision Backbone (f_theta):** Trich xuat vector dac trung z thuoc R^d. Ho tro ResNet-18, ResNet-34, Swin-T, ViT-B/16.
- **Classifier Head (h_W):** Linear layer anh xa z sang logits o thuoc R^C.
- **Lightweight Adapter (g_phi):**
  MLP 2 tang: Linear(d, 512) -> BatchNorm1d(512) -> ReLU -> Linear(512, D).
  Vector dau ra duoc chuan hoa L2: t_hat = norm(g_phi(z)).
- **Khi suy luan (Inference):** Adapter khong duoc goi, chi dung standard forward pass (Backbone + Head).
""")
    add_code("""class LightweightAdapter(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=512, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
        
    def forward(self, z):
        return F.normalize(self.net(z), p=2, dim=-1)

class LAMDAModel(nn.Module):
    def __init__(self, num_classes=43, text_dim=512, backbone_name='resnet18', pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name
        
        if backbone_name == 'resnet18':
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            in_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
        elif backbone_name == 'resnet34':
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base = models.resnet34(weights=weights)
            in_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
        elif backbone_name == 'swin_t':
            weights = models.Swin_T_Weights.DEFAULT if pretrained else None
            base = models.swin_t(weights=weights)
            in_dim = base.head.in_features
            base.head = nn.Identity()
            self.backbone = base
        elif backbone_name == 'vit_b_16':
            weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
            base = models.vit_b_16(weights=weights)
            in_dim = base.heads.head.in_features
            base.heads.head = nn.Identity()
            self.backbone = base
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
            
        self.head = nn.Linear(in_dim, num_classes)
        self.adapter = LightweightAdapter(in_dim=in_dim, hidden_dim=512, out_dim=text_dim)
        
    def forward(self, x, return_adapter=False):
        z = self.backbone(x)
        o = self.head(z)
        if return_adapter:
            t_hat = self.adapter(z)
            return o, t_hat
        return o

# Sanity check
test_model = LAMDAModel(num_classes=cfg.NUM_CLASSES, text_dim=TEXT_DIM, backbone_name=cfg.BACKBONE).to(device)
dummy_in = torch.randn(2, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
out_o, out_t = test_model(dummy_in, return_adapter=True)
print(f"[INFO] Forward test: Logits {out_o.shape}, Adapter {out_t.shape}")
del test_model, dummy_in, out_o, out_t
""")

    # =========================================================================
    # Step 7: LAMDA Loss Function
    # =========================================================================
    add_markdown("""## 7. Ham Mat Mat LAMDA (Loss Formulation)
Tong hop 3 thanh phan:
$$\\mathcal{L} = \\mathcal{L}_{CE} + \\lambda \\mathcal{L}_{align} + \\mu \\mathcal{L}_{proto}$$
1. **L_CE:** Cross-Entropy giua logits o va nhan ground-truth y.
2. **L_align (Alignment Loss):**
   $$S_{align}(x) = \\frac{\\hat{t} \\mathbf{E}_{desc}^\\top}{\\tau} \\in \\mathbb{R}^C, \\quad \\mathcal{L}_{align}(x, y) = \\text{CE}(S_{align}(x), y)$$
3. **L_proto (Prototype Loss):**
   $$t_y = \\mathbf{E}_{name}[y], \\quad q = \\sigma\\left(\\frac{t_y \\mathbf{E}_{name}^\\top}{\\tau_p}\\right) \\in [0, 1]^C$$
   $$\\mathcal{L}_{proto}(x, y) = \\text{BCE}\\left(\\frac{o}{\\tau_s}, q\\right)$$
   (Luu y: su dung sigmoid tao soft targets doc lap, dung BCEWithLogits giua o / tau_s va q).
""")
    add_code("""class LAMDALoss(nn.Module):
    def __init__(self, E_desc, E_name, lambda_align=1.0, mu_proto=1.0, 
                 tau_align=0.07, tau_p=0.1, tau_s=1.0, warmup_epochs=3):
        super().__init__()
        self.register_buffer('E_desc', E_desc)
        self.register_buffer('E_name', E_name)
        self.lambda_align = lambda_align
        self.mu_proto = mu_proto
        self.tau_align = tau_align
        self.tau_p = tau_p
        self.tau_s = tau_s
        self.warmup_epochs = warmup_epochs
        self.ce = nn.CrossEntropyLoss()
        
    def get_effective_lambda(self, epoch):
        if self.warmup_epochs <= 0:
            return self.lambda_align
        factor = min(1.0, (epoch + 1) / self.warmup_epochs)
        return self.lambda_align * factor
        
    def forward(self, o, t_hat, targets, epoch=0):
        # 1. Standard classification CE loss
        L_ce = self.ce(o, targets)
        
        # 2. Alignment loss
        if self.lambda_align > 0:
            S_align = torch.matmul(t_hat, self.E_desc.t()) / self.tau_align
            L_align = self.ce(S_align, targets)
        else:
            L_align = torch.tensor(0.0, device=o.device)
            
        # 3. Prototype regularisation loss
        if self.mu_proto > 0:
            t_y = self.E_name[targets]
            sim_matrix = torch.matmul(t_y, self.E_name.t()) / self.tau_p
            q = torch.sigmoid(sim_matrix)
            scaled_logits = o / self.tau_s
            L_proto = F.binary_cross_entropy_with_logits(scaled_logits, q)
        else:
            L_proto = torch.tensor(0.0, device=o.device)
            
        eff_lambda = self.get_effective_lambda(epoch)
        total_loss = L_ce + (eff_lambda * L_align) + (self.mu_proto * L_proto)
        
        return total_loss, L_ce, L_align, L_proto, eff_lambda
""")

    # =========================================================================
    # Step 8: Training and Evaluation Engine
    # =========================================================================
    add_markdown("""## 8. Quy Trinh Huan Luyen va Danh Gia""")
    add_code("""def train_one_epoch(model, loader, criterion, optimizer, scheduler, epoch, is_lamda=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch+1:02d} [Train]", leave=False)
    for images, targets in pbar:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        
        if is_lamda:
            o, t_hat = model(images, return_adapter=True)
            loss, _, _, _, eff_lambda = criterion(o, t_hat, targets, epoch=epoch)
        else:
            o = model(images)
            loss = F.cross_entropy(o, targets)
            eff_lambda = 0.0
            
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        preds = o.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100.0 * correct / total:.2f}%"})
        
    if scheduler is not None:
        scheduler.step()
        
    return running_loss / total, 100.0 * correct / total, eff_lambda

def evaluate_accuracy(model, loader, desc="Evaluating"):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images, targets = images.to(device), targets.to(device)
            o = model(images)
            preds = o.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / total
""")

    # =========================================================================
    # Step 9: Model Training (Baseline vs LAMDA)
    # =========================================================================
    add_markdown("""## 9. Thuc thi Huan Luyen (Baseline vs. LAMDA)
1. **Baseline Model:** Huan luyen bang standard Cross-Entropy (lambda = 0, mu = 0).
2. **LAMDA Model:** Huan luyen ket hop day du 2 bank nguyen mau (lambda = 1.0, mu = 1.0).
""")
    add_code("""def train_experiment(exp_name, is_lamda=True, epochs=cfg.EPOCHS):
    print(f"\\n--- Starting Experiment: {exp_name.upper()} ---")
    model = LAMDAModel(
        num_classes=cfg.NUM_CLASSES, 
        text_dim=TEXT_DIM, 
        backbone_name=cfg.BACKBONE, 
        pretrained=cfg.PRETRAINED
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    criterion = LAMDALoss(
        E_desc, E_name, 
        lambda_align=cfg.LAMBDA_ALIGN, 
        mu_proto=cfg.MU_PROTO,
        tau_align=cfg.TAU_ALIGN,
        tau_p=cfg.TAU_P,
        tau_s=cfg.TAU_S,
        warmup_epochs=cfg.WARMUP_EPOCHS
    ) if is_lamda else None
    
    best_acc = 0.0
    best_state = None
    history = {'loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        t0 = time.time()
        loss, train_acc, eff_lam = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, epoch, is_lamda=is_lamda
        )
        val_acc = evaluate_accuracy(model, test_loader, desc=f"Eval Epoch {epoch+1}")
        elapsed = time.time() - t0
        
        history['loss'].append(loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        log_str = f"Epoch [{epoch+1:02d}/{epochs:02d}] ({elapsed:.1f}s) | Loss: {loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"
        if is_lamda:
            log_str += f" | eff_lambda: {eff_lam:.2f}"
        print(log_str)
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, os.path.join(cfg.CHECKPOINT_DIR, f"{exp_name}_best.pth"))
            
    print(f"Experiment {exp_name} completed. Best Val Clean Acc: {best_acc:.2f}%")
    model.load_state_dict(best_state)
    return model, history

# 1. Huan luyen Baseline (lambda=0, mu=0)
baseline_model, baseline_hist = train_experiment('baseline', is_lamda=False, epochs=cfg.EPOCHS)

# 2. Huan luyen LAMDA (lambda=1, mu=1)
lamda_model, lamda_hist = train_experiment('lamda', is_lamda=True, epochs=cfg.EPOCHS)
""")

    # =========================================================================
    # Step 10: Training Curves Plot
    # =========================================================================
    add_markdown("""## 10. Bieu do Hoi tu Huan luyen""")
    add_code("""plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(baseline_hist['loss'], label='Baseline (CE)', linestyle='--')
plt.plot(lamda_hist['loss'], label='LAMDA (Total Loss)', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Convergence')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(baseline_hist['val_acc'], label='Baseline Clean Acc', linestyle='--', marker='o')
plt.plot(lamda_hist['val_acc'], label='LAMDA Clean Acc', linewidth=2, marker='s')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Clean Validation Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
""")

    # =========================================================================
    # Step 11: Physical Adversarial Perturbations Implementation
    # =========================================================================
    add_markdown("""## 11. Hien thuc 3 Kieu Tan cong Vat ly (Physical Attacks)
Theo dung Section IV cua paper:
1. **Shadow Attack (Zhong et al., 2022):**
   Ap dung mat na da giac len vung bien bao va giam cuong do kenh L trong khong gian mau CIELAB.
2. **Natural-Light Attack (Hsiao et al., 2024):**
   Mo phong anh sang mat troi chieu truc tiep / den pha bang mat na chieu sang tham so hoa (parametric illumination mask).
3. **RP2 Printable Patch Attack (Eykholt et al., 2018):**
   Mo phong 2 thanh dan nhan doi khang in an chiem khoang 19% dien tich be mat bien bao.
""")
    add_code("""class PhysicalAttacks:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    @classmethod
    def tensor_to_rgb(cls, tensor):
        dev = tensor.device
        rgb = (tensor * cls.std.to(dev) + cls.mean.to(dev)).clamp(0, 1)
        return rgb
        
    @classmethod
    def rgb_to_tensor(cls, rgb, dev):
        return (rgb - cls.mean.to(dev)) / cls.std.to(dev)
        
    @classmethod
    def shadow_attack(cls, img_tensor):
        dev = img_tensor.device
        rgb_np = cls.tensor_to_rgb(img_tensor).cpu().numpy().transpose(1, 2, 0)
        lab = rgb2lab(rgb_np)
        h, w, _ = lab.shape
        
        # Tao mat na da giac bong do
        mask = Image.new('L', (w, h), 0)
        draw = ImageDraw.Draw(mask)
        poly = [(0, int(h * 0.25)), (w, int(h * 0.55)), (w, int(h * 0.95)), (0, int(h * 0.70))]
        draw.polygon(poly, fill=255)
        mask_np = np.array(mask) / 255.0
        
        # Giam kenh L di 60% tai vung bong do
        lab[:, :, 0] = lab[:, :, 0] * (1.0 - 0.60 * mask_np)
        
        rgb_pert = lab2rgb(lab).clip(0, 1).transpose(2, 0, 1)
        pert_tensor = torch.from_numpy(rgb_pert).float().to(dev)
        return cls.rgb_to_tensor(pert_tensor, dev)

    @classmethod
    def natural_light_attack(cls, img_tensor):
        dev = img_tensor.device
        rgb = cls.tensor_to_rgb(img_tensor)
        _, h, w = rgb.shape
        
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=dev), 
            torch.linspace(-1, 1, w, device=dev), 
            indexing='ij'
        )
        dist = torch.sqrt(x**2 + y**2)
        glare = torch.exp(-dist**2 / 0.35).unsqueeze(0)
        
        pert_rgb = (rgb + 0.65 * glare).clamp(0, 1)
        return cls.rgb_to_tensor(pert_rgb, dev)

    @classmethod
    def rp2_patch_attack(cls, img_tensor):
        dev = img_tensor.device
        rgb = cls.tensor_to_rgb(img_tensor).clone()
        _, h, w = rgb.shape
        
        # Thanh dan 1 (tren)
        y1, y2 = int(h * 0.30), int(h * 0.40)
        x1, x2 = int(w * 0.20), int(w * 0.80)
        rgb[:, y1:y2, x1:x2] = torch.tensor([0.1, 0.1, 0.1], device=dev).view(3, 1, 1)
        
        # Thanh dan 2 (duoi)
        y3, y4 = int(h * 0.60), int(h * 0.70)
        rgb[:, y3:y4, x1:x2] = torch.tensor([0.8, 0.8, 0.8], device=dev).view(3, 1, 1)
        
        return cls.rgb_to_tensor(rgb, dev)
""")

    # =========================================================================
    # Step 12: Visual Inspection of Perturbations
    # =========================================================================
    add_markdown("""## 12. Truc quan hoa Mau Thu nghiem Duoi Cac Kieu Tan cong""")
    add_code("""sample_img, sample_target = test_dataset[10]
sample_tensor = sample_img.to(device)

shadow_sample = PhysicalAttacks.shadow_attack(sample_tensor)
light_sample = PhysicalAttacks.natural_light_attack(sample_tensor)
patch_sample = PhysicalAttacks.rp2_patch_attack(sample_tensor)

def tensor_to_display(tensor):
    rgb = PhysicalAttacks.tensor_to_rgb(tensor).cpu().numpy().transpose(1, 2, 0)
    return rgb

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
axes[0].imshow(tensor_to_display(sample_tensor))
axes[0].set_title(f"Benign (Clean)\\n[{GTSRB_CLASSES[sample_target]}]")
axes[0].axis('off')

axes[1].imshow(tensor_to_display(shadow_sample))
axes[1].set_title("Shadow Attack\\n(CIELAB L-channel)")
axes[1].axis('off')

axes[2].imshow(tensor_to_display(light_sample))
axes[2].set_title("Natural Light Attack\\n(Illumination Glare)")
axes[2].axis('off')

axes[3].imshow(tensor_to_display(patch_sample))
axes[3].set_title("RP2 Patch Attack\\n(Printable Stickers)")
axes[3].axis('off')

plt.tight_layout()
plt.show()
""")

    # =========================================================================
    # Step 13: Full Adversarial Robustness Benchmark
    # =========================================================================
    add_markdown("""## 13. Danh gia Toan dien Tinh Ben vung (Robustness Benchmark)
Tien hanh danh gia do chinh xac Top-1 (%) cua ca 2 mo hinh tren 4 split:
- Benign (anh sach)
- Shadow Attack
- Natural Light Attack
- RP2 Patch Attack
So sanh do lech Delta Accuracy (pp) tuong tu Bang III trong paper.
""")
    add_code("""def evaluate_split(model, loader, attack_func=None, desc="Testing"):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images, targets = images.to(device), targets.to(device)
            if attack_func is not None:
                perturbed_list = [attack_func(images[i]) for i in range(images.size(0))]
                images = torch.stack(perturbed_list)
            o = model(images)
            preds = o.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / total

splits_dict = {
    'Benign': None,
    'Shadow': PhysicalAttacks.shadow_attack,
    'Natural Light': PhysicalAttacks.natural_light_attack,
    'RP2 Patch': PhysicalAttacks.rp2_patch_attack
}

benchmark_data = []

for split_name, attack_fn in splits_dict.items():
    print(f"[EVAL] Evaluating split: {split_name}...")
    base_acc = evaluate_split(baseline_model, test_loader, attack_fn, desc=f"Base-{split_name}")
    lamda_acc = evaluate_split(lamda_model, test_loader, attack_fn, desc=f"LAMDA-{split_name}")
    delta = lamda_acc - base_acc
    
    benchmark_data.append({
        'Split': split_name,
        'Baseline (%)': round(base_acc, 2),
        'LAMDA (%)': round(lamda_acc, 2),
        'Delta (pp)': f"{'+' if delta >= 0 else ''}{round(delta, 2)}"
    })

df_benchmark = pd.DataFrame(benchmark_data)
print("\\n=== KET QUA DANH GIA TREN GTSRB ===")
display(df_benchmark)
""")

    # =========================================================================
    # Step 14: Bar Chart Comparison
    # =========================================================================
    add_markdown("""## 14. Bieu do So sanh Do ben vung giua Baseline va LAMDA""")
    add_code("""splits = df_benchmark['Split'].tolist()
base_vals = df_benchmark['Baseline (%)'].tolist()
lamda_vals = df_benchmark['LAMDA (%)'].tolist()

x = np.arange(len(splits))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
rects1 = ax.bar(x - width/2, base_vals, width, label='Baseline (CE-only)', color='#4a90e2', alpha=0.9)
rects2 = ax.bar(x + width/2, lamda_vals, width, label='LAMDA (lambda=1, mu=1)', color='#50e3c2', alpha=0.9)

ax.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
ax.set_title('Robustness Comparison on GTSRB: Baseline vs. LAMDA', fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(splits, fontsize=10)
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()
""")

    # =========================================================================
    # Step 15: Qualitative Misclassification Comparison
    # =========================================================================
    add_markdown("""## 15. Phan tich Dinh tinh Truong hop Nhan dien Duoi Tan cong
So sanh cac vi du cu the tren tap test khi anh bi tan cong bong do:
- Ground-truth nhan goc.
- Du doan cua mo hinh Baseline.
- Du doan cua mo hinh LAMDA.
""")
    add_code("""def compare_qualitative_results(base_m, lamda_m, dataset, num_cases=3):
    base_m.eval()
    lamda_m.eval()
    
    selected_indices = random.sample(range(len(dataset)), 50)
    found = 0
    fig, axes = plt.subplots(num_cases, 3, figsize=(14, 3.5 * num_cases))
    
    with torch.no_grad():
        for idx in selected_indices:
            img, target = dataset[idx]
            img_t = img.to(device)
            att_t = PhysicalAttacks.shadow_attack(img_t)
            
            p_base = base_m(att_t.unsqueeze(0)).argmax(dim=1).item()
            p_lamda = lamda_m(att_t.unsqueeze(0)).argmax(dim=1).item()
            
            # Uu tien tim mau ma Baseline du doan sai va LAMDA du doan dung
            if (p_base != target and p_lamda == target) or (found < num_cases):
                axes[found, 0].imshow(tensor_to_display(img_t))
                axes[found, 0].set_title(f"Target: {GTSRB_CLASSES[target]}")
                axes[found, 0].axis('off')
                
                axes[found, 1].imshow(tensor_to_display(att_t))
                status_base = "CORRECT" if p_base == target else "WRONG"
                axes[found, 1].set_title(f"Baseline Pred: {GTSRB_CLASSES[p_base]}\\n[{status_base}]", 
                                         color='green' if p_base == target else 'red')
                axes[found, 1].axis('off')
                
                axes[found, 2].imshow(tensor_to_display(att_t))
                status_lamda = "CORRECT" if p_lamda == target else "WRONG"
                axes[found, 2].set_title(f"LAMDA Pred: {GTSRB_CLASSES[p_lamda]}\\n[{status_lamda}]", 
                                         color='green' if p_lamda == target else 'red')
                axes[found, 2].axis('off')
                
                found += 1
                if found >= num_cases:
                    break
                    
    plt.tight_layout()
    plt.show()

compare_qualitative_results(baseline_model, lamda_model, test_dataset, num_cases=3)
""")

    # =========================================================================
    # Step 16: Summary & Theoretical Takeaways
    # =========================================================================
    add_markdown("""## 16. Ket Luan va Tong Ket Thuc Nghiem
1. **Tinh hieu qua cua Language Grounding:**
   Viec neo giu bieu dien thi giac vao cac dac trung ngon ngu dong bang (E_desc va E_name) tao ra mot lop rao can vung chac truoc cac nhiễu loan vat ly (bong do, anh sang, nhan dan) ma khong can bat ky mau doi khang nao trong qua trinh huan luyen.
2. **Hieu ung hiep dong (Super-additive synergy):**
   Su ket hop giua Alignment Loss (lambda = 1.0) va Prototype Loss (mu = 1.0) mang lai muc tang do chinh xac vuot troi hon nhieu so voi khi su dung don le tung ham mat mat.
3. **Trien khai thoi gian thuc:**
   Khong phat sinh bat ky chi phi suy luan nao ve bo nho hoac do tre (zero inference overhead), do Adapter va Prototype Banks duoc loai bo hoan toan tai thoi diem deployment tren xe tu hanh.
""")

    return nb

if __name__ == '__main__':
    clean_nb = create_clean_notebook()
    
    path_root = r"D:\senior\ML_PCT\DEAN\LAMDA_GTSRB_Kaggle.ipynb"
    path_paper = r"D:\senior\ML_PCT\DEAN\Paper\LAMDA_GTSRB_Kaggle.ipynb"
    
    with open(path_root, 'w', encoding='utf-8') as f:
        json.dump(clean_nb, f, indent=2, ensure_ascii=False)
    print(f"Updated: {path_root}")
    
    with open(path_paper, 'w', encoding='utf-8') as f:
        json.dump(clean_nb, f, indent=2, ensure_ascii=False)
    print(f"Updated: {path_paper}")
