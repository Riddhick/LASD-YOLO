# train_hybrid_yolov11_advanced.py
import torch
from ultralytics import YOLO

# ------------------ Settings ------------------
yaml_model = "./yolov11l.yaml"  # your custom hybrid YAML
#pretrained_weights = "yolo11l.pt"      	# pretrained YOLOv11 (use it if want to train with pre-trained weights )
data_yaml = "./visdrone.yaml"   	# dataset info: train/val/names

# ------------------ Hyperparameters ------------------
img_size = [512,1024]
epochs = 300
batch_size = 4
accumulate = max(round(16 / batch_size), 1)
device = 0,1 
workers = 4
fp16 = True
multi_scale = [512, 640, 768, 960, 1024]
ema = True

# ------------------ Load model ------------------
model = YOLO(yaml_model)

# 2. Load pre-trained weights, transferring any matching layers
# model.load(pretrained_weights)# override with hybrid 4-scale YAML

# ------------------ Training ------------------
results = model.train(
    data=data_yaml,
    epochs=epochs,
    imgsz=img_size,
    batch=batch_size,
    device=device,
    workers=workers,

    # Optimizer
    optimizer='AdamW',       # using AdamW for hybrid model
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.05,
    warmup_epochs=5,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,

    # Loss scaling
    box=7.5,
    cls=0.5,   #optional

    
    cos_lr=True,

    # Multi-scale
    multi_scale=True,       

    # Misc
    val=True,
    save_period=10,
    amp=True, 
    plots = True             
)

# ------------------ Evaluate ------------------
metrics = model.val()
print("Validation metrics:", metrics)
