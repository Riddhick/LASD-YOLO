# 🚀 LASD YOLO : ight-weight area attention based small object detector for UAV/aerial platforms

---

## 📌 Overview

This repository provides a **fully reproducible pipeline** for:

* Training a **custom hybrid YOLOv11 architecture**
* Evaluating performance on **small objects (VisDrone dataset)**
* Introducing a **Bottom-K metric** to explicitly measure small-object detection quality

---

## 📂 Repository Structure

```
├── yolo_train.py        # Training script
├── yolo11.yaml         # Custom YOLOv11 architecture
├── visdrone.yaml       # Dataset configuration
├── mdoa.py             # Small-object evaluation script
├── outputs/            # visual outputs (auto-generated)
├── Abalation Studies Gradcam Visualisations/  
├── Abalation Studies Models/
├── Abalation Studies training/ 
└── README.md
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/Riddhick/LASD-YOLO.git
cd LASD-YOLO
```

### 2. Create Environment

```bash
conda create -n yolo11 python=3.9 -y
conda activate yolo11
```

### 3. Install Dependencies

```bash
pip install ultralytics torch torchvision tqdm numpy
```

---

## 📊 Dataset Setup (VisDrone)

Download dataset:
[https://github.com/VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset)

Update paths in `visdrone.yaml`:

```yaml
train: /path/to/train/images
val:   /path/to/val/images
```

Ensure labels are in YOLO format:

```
class cx cy w h
```

---

## 🧠 Model Architecture

* Based on YOLOv11
* Replaced Conv blocks with DWConv blocks
* Replaced last 2 C3k2 blocks in backbone with A2C2f blocks
* 4-scale detection (P2, P3, P4, P5)
* Designed for small object sensitivity

Modify architecture in:

```
yolo11.yaml
```

---

## 🏋️ Training

Run training:

```bash
python yolo_train.py
```

### Training Configuration

| Parameter   | Value   |
| ----------- | ------- |
| Epochs      | 300     |
| Batch Size  | 4       |
| Optimizer   | AdamW   |
| Multi-scale | Enabled |
| AMP         | Enabled |
| EMA         | Enabled |

---

## 📈 Standard Evaluation

Automatically runs after training:

```python
metrics = model.val()
```

---

## 🔬 Small Object Evaluation (Bottom-K Metric)

Run:

```bash
python mdoa.py \
    --model runs/detect/train/weights/best.pt \
    --images /path/to/val/images \
    --labels /path/to/val/labels
```

---

## 📊 Results

### 🔹 Main Results

| Metric       | Value |
| ------------ | ----- |
| mAP@0.5      | 55.9%  |
| mAP@0.5:0.95 | 36.8%  |


---

### 🔹 Small Object Performance (Bottom-K)

| K (%) | Count | Mean Area | Median | P90  |
| ----- | ----- | --------- | ------ | ---- |
| 5%    | 1565  | 0.000061  | 0.000062 | 0.000081 |
| 10%   | 3131  | 0.000085  | 0.000087 | 0.000121 |
| 20%   | 6262  | 0.000129  | 0.000128 | 0.000201 |

---



## 📸 Qualitative Results

Add visual outputs here:

```
outputs/
├── yolo_l/
├── yolo_m/
└── yolo_n/
```

Example:

![Sample Output](outputs/yolo_l/l1.jpg)

---

## 🧪 Reproducibility Checklist

* [ ] Same dataset split
* [ ] Same hyperparameters
* [ ] Same random seed
* [ ] Same GPU setup
* [ ] Deterministic mode enabled

Optional:

```bash
export CUBLAS_WORKSPACE_CONFIG=:16:8
```

---

## 🔧 Customization

Modify parameters in:

* `yolo_train.py` → training config
* `mdoa.py` → evaluation thresholds
* `yolo11.yaml` → architecture

---

## 🚀 Future Work

* Add COCO evaluation comparison
* Improve small-object loss functions
* Add visualization dashboards
* Extend to DOTA dataset

---

## 📜 License

Ultralytics YOLO (AGPL-3.0)

---

## 🤝 Citation

```bibtex
@misc{hybrid_yolo11_small_object,
  title={LASD-YOLO : ight-weight area attention based small object detector for UAV/aerial platforms},
  author={Riddhick Dalal},
  year={2026}
}
```

---

## 💡 Key Insight

Traditional mAP does not capture **small-object performance** effectively.

This repository introduces a **Bottom-K evaluation metric** to explicitly measure it.
