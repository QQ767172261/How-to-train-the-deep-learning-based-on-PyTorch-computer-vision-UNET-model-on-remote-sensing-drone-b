大规模遥感建筑物变化检测数据集
遥感变化数据集
由 637 幅尺寸为 1024 × 1024 像素的超高分辨率（VHR，0.5 米/像素）谷歌地球（GE）图像补丁对组成。时间跨度为 5 至 14 年的位时图像具有显著的土地利用变化，尤其是建筑增长。涵盖各种类型的建筑，如别墅住宅、高层公寓、小型车库和大型仓库。在此，我们重点关注与建筑相关的变化，包括建筑增长（从土壤/草地/硬化地面或在建建筑到新建筑区域的变化）和建筑衰退。这些位时图像由遥感图像判读专家使用二进制标签（1 表示变化，0 表示不变）进行标注。数据集中的每个样本都由一位标注者进行标注，然后由另一位标注者进行复核，以生成高质量的标注。
位时图像来自美国德克萨斯州多个城市的 20 个不同区域，包括奥斯汀、莱克韦、蜜蜂洞、布达、凯尔、庄园、普弗鲁格维尔莱克斯、滴水泉等。
数据集大小：637对，共2.3G
图像大小：1024×1024
分辨率：VHR,0.5m
数据类型: RGB图像

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bc151182494845378ff3f9f1826203c9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c6952ce817554e92b7348d2fec43ba84.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/35b654c74baa4623b748134f95556738.png)
U-Net 模型训练代码**（基于 PyTorch），适用于双时相遥感图像的变化检测任务。

---
以下为代码示例，仅供参考学习
## ✅ 一、遥感建筑物变化检测数据集（表格）

| **项目** | **详情** |
| :--- | :--- |
| **数据集名称** | 大规模遥感建筑物变化检测数据集 |
| **数据类型** | 双时相（Bi-temporal）RGB 遥感图像 |
| **图像总数** | 637 对（即 1274 张单图） |
| **图像尺寸** | 1024 × 1024 像素 |
| **空间分辨率** | 超高分辨率（VHR），0.5 米/像素 |
| **数据来源** | Google Earth（GE） |
| **时间跨度** | 5 至 14 年 |
| **地理范围** | 美国德克萨斯州多个城市（奥斯汀、莱克韦、蜜蜂洞等 20 个区域） |
| **标注类型** | 二值变化图（Binary Change Map） |
| **标签含义** | 1：有变化（建筑增长或衰退），0：无变化 |
| **标注方式** | 由遥感专家标注 + 二次复核，确保高质量 |
| **关注变化类型** | 建筑物增长（如新建住宅、仓库）、建筑物衰退（拆除） |
| **建筑类型** | 别墅住宅、高层公寓、小型车库、大型仓库等 |
| **数据格式** | RGB 图像（.png 或 .tif），标签为单通道灰度图（0/1） |
| **数据大小** | 约 2.3 GB |
| **适用任务** | 遥感图像变化检测、语义分割 |
| **推荐模型** | U-Net, FC-EF, SNUNet, ChangeNet 等 |

---

## ✅ 二、U-Net 遥感变化检测训练代码（PyTorch）

> 本代码使用 **PyTorch + TorchVision** 实现双时相 U-Net 变化检测模型，输入为两幅 1024×1024 的 RGB 图像（t1 和 t2），输出为二值变化图。

---

### 📁 1. 数据集目录结构建议

```
change_detection_dataset/
├── t1/                   # 时间点1 图像（637张）
│   ├── 00001.png
│   └── ...
├── t2/                   # 时间点2 图像（637张）
│   ├── 00001.png
│   └── ...
├── masks/                # 二值变化标签（637张，单通道）
│   ├── 00001.png
│   └── ...
└── train_val_test_ids/   # 可选：保存 train/val/test 划分
```

---

### 📦 2. 安装依赖

```bash
pip install torch torchvision matplotlib scikit-image opencv-python numpy
```

---

### 🧱 3. U-Net 模型定义（双时相输入）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16

class UNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super(UNet, self).__init__()
        # 使用 VGG16 特征提取器作为编码器（可替换为 ResNet）
        vgg = vgg16(pretrained=True).features

        # 编码器（共享权重或独立，此处为独立）
        self.enc1 = self.conv_block(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = self.conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = self.conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = self.conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2, 2)

        # 中间层
        self.bottleneck = self.conv_block(512, 1024)

        # 解码器
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)

        # 输出层
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):
        # 将 t1 和 t2 拼接为 6 通道输入
        x = torch.cat([x1, x2], dim=1)  # [B, 6, H, W]

        # 编码器
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        # Bottleneck
        b = self.bottleneck(p4)

        # 解码器
        u4 = self.upconv4(b)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))
        u3 = self.upconv3(d4)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = self.upconv2(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.upconv1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        # 输出
        out = self.final(d1)
        return self.sigmoid(out)
```

---

### 📚 4. 数据集加载器

```python
import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class ChangeDetectionDataset(Dataset):
    def __init__(self, root_dir, image_ids, transform=None):
        self.root_dir = root_dir
        self.image_ids = image_ids
        self.transform = transform
        self.t1_dir = os.path.join(root_dir, 't1')
        self.t2_dir = os.path.join(root_dir, 't2')
        self.mask_dir = os.path.join(root_dir, 'masks')

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        t1_path = os.path.join(self.t1_dir, f"{img_id}.png")
        t2_path = os.path.join(self.t2_dir, f"{img_id}.png")
        mask_path = os.path.join(self.mask_dir, f"{img_id}.png")

        t1 = Image.open(t1_path).convert("RGB")
        t2 = Image.open(t2_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 灰度图

        if self.transform:
            t1 = self.transform(t1)
            t2 = self.transform(t2)
            mask = transforms.ToTensor()(mask)  # [1, H, W]

        return t1, t2, mask

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet 归一化
])

# 划分训练/验证集（示例）
all_ids = [f"{i:05d}" for i in range(1, 638)]  # 00001 ~ 00637
train_ids = all_ids[:510]   # 80%
val_ids = all_ids[510:]     # 20%

train_dataset = ChangeDetectionDataset('change_detection_dataset', train_ids, transform=transform)
val_dataset = ChangeDetectionDataset('change_detection_dataset', val_ids, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)
```

---

### 🔥 5. 训练循环

```python
import torch.optim as optim
from sklearn.metrics import jaccard_score, f1_score
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.BCELoss()  # 二值交叉熵损失

num_epochs = 100

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    for t1, t2, mask in train_loader:
        t1, t2, mask = t1.to(device), t2.to(device), mask.to(device)

        optimizer.zero_grad()
        outputs = model(t1, t2)
        loss = criterion(outputs, mask)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {train_loss/len(train_loader):.4f}")

    # 验证（每10轮）
    if (epoch + 1) % 10 == 0:
        model.eval()
        val_iou = 0.0
        with torch.no_grad():
            for t1, t2, mask in val_loader:
                t1, t2, mask = t1.to(device), t2.to(device), mask.to(device)
                outputs = model(t1, t2)
                preds = (outputs > 0.5).float().cpu().numpy()
                targets = mask.cpu().numpy()

                # 计算 IoU（逐 batch）
                for i in range(preds.shape[0]):
                    val_iou += jaccard_score(targets[i].flatten(), preds[i].flatten())

        print(f"Validation IoU: {val_iou / len(val_loader):.4f}")
```

---

### 📈 6. 模型保存

```python
torch.save(model.state_dict(), "unet_change_detection.pth")
print("✅ 模型已保存")
```

---

## ✅ 三、训练结果评估指标

| 指标 | 公式 | 说明 |
|------|------|------|
| **IoU (Jaccard Index)** | \( \frac{TP}{TP + FP + FN} \) | 变化区域重合度 |
| **F1 Score** | \( 2 \times \frac{Precision \times Recall}{Precision + Recall} \) | 综合精度与召回 |
| **Precision** | \( \frac{TP}{TP + FP} \) | 正确检测出的变化 |
| **Recall** | \( \frac{TP}{TP + FN} \) | 检测出的真实变化比例 |

---

✅ **总结**：  
该 U-Net 模型专为 **双时相遥感图像变化检测** 设计，适用于您的 **637 对超高分辨率图像** 数据集。训练完成后可用于：
- 城市扩张监测
- 灾后损毁评估
- 违章建筑识别
- 土地利用变化分析

如需提供 **SNUNet、FC-EF** 等更先进变化检测模型代码，或 **TensorBoard 可视化**、**多尺度训练** 支持，请继续告知。
