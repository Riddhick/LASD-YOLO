import os
import argparse
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# ============================================================
# Geometry utilities
# ============================================================

def yolo_to_xyxy(box):
    cx, cy, w, h = box
    return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]

def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = box_area(b1) + box_area(b2) - inter
    return inter / union if union > 0 else 0.0

# ============================================================
# Matching
# ============================================================

def match_gt_pred(gt, preds, iou_thr=0.5):
    preds = sorted(preds, key=lambda x: x["score"], reverse=True)
    matched_gt = set()
    matched = []

    for p in preds:
        best_iou, best_gt = 0.0, -1
        for gi, g in enumerate(gt):
            if gi in matched_gt:
                continue
            if p["class"] != g["class"]:
                continue

            v = iou(p["bbox"], g["bbox"])
            if v >= iou_thr and v > best_iou:
                best_iou, best_gt = v, gi

        if best_gt >= 0:
            matched_gt.add(best_gt)
            matched.append(best_gt)

    return matched

# ============================================================
# Load GT
# ============================================================

def load_gt(label_path):
    gt = []
    with open(label_path) as f:
        for line in f:
            cls, cx, cy, w, h = map(float, line.split())
            gt.append({
                "class": int(cls),
                "bbox": yolo_to_xyxy((cx, cy, w, h))
            })
    return gt

# ============================================================
# Bottom-K metric
# ============================================================

def bottom_k_metrics(areas, k):
    areas = np.sort(areas)
    n = max(1, int(len(areas) * k / 100))
    subset = areas[:n]

    return {
        "count": len(subset),
        "mean": float(np.mean(subset)),
        "median": float(np.median(subset)),
        "p90": float(np.percentile(subset, 90))
    }

# ============================================================
# Core Evaluator
# ============================================================

def evaluate_small_objects(
    model_path,
    image_dir,
    label_root,
    iou_thr=0.5,
    conf=0.001,
    iou_nms=0.7,
    percents=(5, 10, 20)
):
    model = YOLO(model_path)
    detected_areas = []

    results = model.predict(
        source=image_dir,
        conf=conf,
        iou=iou_nms,
        stream=True,
        verbose=False
    )

    for r in tqdm(results, desc="Processing"):
        img_name = os.path.splitext(os.path.basename(r.path))[0]
        label_path = os.path.join(label_root, img_name + ".txt")

        if not os.path.exists(label_path):
            continue

        gt = load_gt(label_path)

        preds = []
        if r.boxes is not None:
            for b in r.boxes:
                preds.append({
                    "class": int(b.cls.item()),
                    "score": float(b.conf.item()),
                    "bbox": yolo_to_xyxy(b.xywhn[0].cpu().numpy())
                })

        for gi in match_gt_pred(gt, preds, iou_thr):
            detected_areas.append(box_area(gt[gi]["bbox"]))

    detected_areas = np.array(detected_areas)

    summary = {
        "total_matches": int(len(detected_areas)),
        "metrics": {}
    }

    for p in percents:
        summary["metrics"][p] = bottom_k_metrics(detected_areas, p)

    return summary

# ============================================================
# CLI Interface
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Small Object Detection Evaluator")

    parser.add_argument("--model", required=True, help="Path to YOLO model")
    parser.add_argument("--images", required=True, help="Validation image directory")
    parser.add_argument("--labels", required=True, help="Label directory")
    parser.add_argument("--iou_thr", type=float, default=0.5)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou_nms", type=float, default=0.7)

    args = parser.parse_args()

    result = evaluate_small_objects(
        model_path=args.model,
        image_dir=args.images,
        label_root=args.labels,
        iou_thr=args.iou_thr,
        conf=args.conf,
        iou_nms=args.iou_nms
    )

    print("\n================ RESULTS ================")
    print(f"Total correct detections: {result['total_matches']}")

    for p, stats in result["metrics"].items():
        print(f"\nBottom {p}% Small Object Metric")
        print("-" * 35)
        print(f"Count  : {stats['count']}")
        print(f"Mean   : {stats['mean']:.6f}")
        print(f"Median : {stats['median']:.6f}")
        print(f"P90    : {stats['p90']:.6f}")

# ============================================================

if __name__ == "__main__":
    main()