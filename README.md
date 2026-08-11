# Ecocup Detection — Classical ML vs. YOLOv5x

Object detection project for **SY32 (Computer Vision & Machine Learning)** at the Université de Technologie de Compiègne: detecting reusable *ecocups* in photos. Two approaches were explored — classical classifiers on sliding windows, then a fine-tuned **YOLOv5x** network — and compared in the [full report](report.pdf) (French, 10 pages).

## Dataset

Crowd-sourced by the SY32 class: each student photographed 10 positive images (with an ecocup) and 5 negatives, then hand-labeled the bounding boxes (Pascal VOC XML + CSV). Training used **740 labeled positive images**. *The dataset itself is not distributed in this repo.*

## Approach 1 — Classical classifiers ([src/sliding_window_classifiers.py](src/sliding_window_classifiers.py))

Baseline detectors built from scratch:

- **Sliding window** over the image (configurable window size and stride) with rescaling of each window to 64×64 grayscale, flattened as a feature vector.
- **Random Forest** (scikit-learn): ~0.91 accuracy on window classification.
- **Linear SVM implemented from scratch** — hinge loss, L2 regularization, trained by stochastic gradient descent.
- **Hard negative mining**: run the trained classifier over full negative images, collect the false positives, and re-inject them as additional negative examples for retraining.
- **Non-maximum suppression** via IoU (intersection over union > ½) to merge overlapping detections.

This pipeline works but is slow (thousands of windows per image) and fragile — which motivated the switch to a neural detector.

## Approach 2 — YOLOv5x ([src/yolo_pipeline.py](src/yolo_pipeline.py))

YOLO processes the whole image in a single forward pass (grid cells + anchor boxes), making it fast and able to detect multiple overlapping objects. The pipeline:

1. **Annotation conversion** — parse the Pascal VOC XML labels and convert boxes to YOLO format (normalized center/width/height), with a visual sanity check.
2. **Split** — 80/10/10 train/validation/test, moved into the folder layout YOLOv5 expects.
3. **Training** — fine-tuning `yolov5x` pre-trained weights: 640 px images, batch 16, 100 epochs, single class `ecocup`, on Google Colab GPU (~2h15 for 100 epochs).
4. **Detection** — inference on the test set at 0.1 confidence, then conversion of YOLO outputs → COCO boxes → the course's CSV submission format (via `pybboxes`).

The report also details the theory: YOLOv1 architecture and loss function, anchor boxes (YOLOv2), automatic anchor computation with k-means + genetic algorithm (YOLOv5), and the mosaic / color-space data augmentations.

## Results

Precision / recall / F1 / mAP (%) on the test set, by number of fine-tuning epochs:

| Epochs | Precision | Recall | F1 | mAP |
|---|---|---|---|---|
| 0 (pre-trained only) | 54.3 | 69.1 | 60.8 | 51.0 |
| 10 | 42.3 | 94.9 | 58.5 | 82.1 |
| 50 | 67.9 | 94.9 | **79.1** | 78.4 |
| 100 | 68.3 | 93.4 | 78.9 | 77.0 |

Fine-tuning converges around 50 epochs on this dataset; training longer was limited by the free Colab GPU quota. Identified improvements: a larger positive dataset (740 images is small), ~300 epochs as recommended by the literature, and tuning YOLOv5's ~30 hyperparameters (augmentation probabilities, learning rate…).

## Repo contents

```
report.pdf     Full project report (French)
src/           Data extraction, classical classifiers, YOLOv5 pipeline
figures/       Illustrations used in the report
```

To reproduce the YOLO pipeline, clone [ultralytics/yolov5](https://github.com/ultralytics/yolov5), install its `requirements.txt`, and follow the commands documented in [src/yolo_pipeline.py](src/yolo_pipeline.py) (`train.py`, then `detect.py`).

## Authors

Adrien Eurin · Thomas Bordes — SY32, UTC, June 2022. Supervisors: Philippe Xu, Julien Moreau.
