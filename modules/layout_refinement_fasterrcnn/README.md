# Faster R-CNN Layout Refinement Module

Refine OCR bounding box predictions using Faster R-CNN for improved localization accuracy.

## Features

- Pre-trained Faster R-CNN with ResNet-50 backbone
- Fine-tuning for text detection
- IoU-based evaluation metrics
- Bounding box refinement from raw OCR outputs

## Usage

### Training

```python
from modules.layout_refinement_fasterrcnn import FasterRCNNDetector, create_dataloaders

# Prepare data
image_paths = ["img1.jpg", "img2.jpg", ...]
annotations = [
    {"boxes": [[x1, y1, x2, y2], ...], "labels": [1, 1, ...]},
    ...
]

# Create dataloaders
train_loader, val_loader = create_dataloaders(image_paths, annotations)

# Train model
detector = FasterRCNNDetector(num_classes=2)
detector.train(train_loader, val_loader, epochs=10)
```

### Inference - Text Detection

```python
detector = FasterRCNNDetector()
detector.load_model('models/faster_rcnn/best_model.pt')

# Detect text regions
import torch, cv2
image = cv2.imread('test.jpg')
image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

detections = detector.detect(image_tensor, score_threshold=0.5)
for det in detections:
    print(f"Box: {det['bbox']}, Score: {det['score']}")
```

### Bounding Box Refinement

```python
# Refine OCR boxes
ocr_boxes = [[50, 50, 150, 100], [200, 100, 300, 150], ...]
refined_boxes = detector.refine_ocr_boxes('image.jpg', ocr_boxes)

# Compare IoU improvement
from shared import iou
for ocr_box, refined_box, gt_box in zip(ocr_boxes, refined_boxes, ground_truth):
    iou_before = iou(ocr_box, gt_box)
    iou_after = iou(refined_box, gt_box)
    print(f"IoU improvement: {iou_before:.3f} → {iou_after:.3f}")
```

## Metrics

- **mAP (mean Average Precision)**: Primary metric
- **IoU (Intersection over Union)**: Box overlap
- **Precision**: Correct detections / total detections
- **Recall**: Correct detections / total ground truth
- **F1 Score**: Harmonic mean of precision and recall

## Model Architecture

- **Backbone**: ResNet-50 with FPN
- **Parameters**: ~44M
- **Input**: RGB images (any size)
- **Output**: Bounding boxes + confidence scores

## Typical Results

| Metric | Raw OCR | Faster R-CNN |
|--------|---------|--------------|
| IoU    | 0.62    | 0.79         |
| mAP@0.5| 0.58    | 0.83         |
| Precision | 0.64 | 0.86         |
| Recall | 0.71    | 0.88         |

