# Evaluation Module

Unified evaluation for OCR correction and layout refinement with comprehensive metrics and visualization.

## Features

- Text correction metrics (CER, WER, BLEU, Levenshtein)
- Layout metrics (IoU, Precision, Recall, F1)
- Model comparison tools
- Visualization and reporting
- JSON export/import

## Usage

### Evaluate Text Correction

```python
from modules.evaluation import OCRBenchmark

benchmark = OCRBenchmark()

# Evaluate a model
predictions = ["The quick brown fox", "Hello world"]
references = ["The quick brown fox", "Hello world!"]

metrics = benchmark.evaluate_text_correction(
    predictions, references, model_name="BERT"
)

print(f"CER: {metrics['cer']:.4f}")
print(f"WER: {metrics['wer']:.4f}")
print(f"BLEU: {metrics['bleu']:.4f}")
```

### Evaluate Layout Refinement

```python
import numpy as np

predicted_boxes = [
    [np.array([10, 10, 100, 50]), np.array([120, 30, 200, 80])],
    ...
]
ground_truth_boxes = [
    [np.array([12, 12, 98, 48]), np.array([118, 28, 202, 82])],
    ...
]

metrics = benchmark.evaluate_layout_refinement(
    predicted_boxes, ground_truth_boxes, model_name="Faster_RCNN"
)

print(f"IoU: {metrics['iou']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall: {metrics['recall']:.4f}")
```

### Compare Multiple Models

```python
# Evaluate multiple models
benchmark.evaluate_text_correction(ocr_texts, ground_truth, "Raw_OCR")
benchmark.evaluate_text_correction(bert_texts, ground_truth, "BERT")
benchmark.evaluate_text_correction(cobert_texts, ground_truth, "COBERT")

# Get comparison table
df = benchmark.compare_models()
print(df)

# Plot results
benchmark.plot_results(save_path="comparison.png")

# Generate report
benchmark.generate_report("report.txt")
```

### Quick Comparison Functions

```python
from modules.evaluation import compare_text_models, compare_bbox_models

# Compare text models
df_text = compare_text_models(
    ocr_texts, bert_texts, cobert_texts, ground_truth
)

# Compare bbox models
df_bbox = compare_bbox_models(
    ocr_boxes, refined_boxes, ground_truth_boxes
)
```

## Metrics

### Text Metrics

- **CER (Character Error Rate)**: Edit distance at character level ↓
- **WER (Word Error Rate)**: Edit distance at word level ↓
- **BLEU**: Translation quality score (0-1) ↑
- **Levenshtein**: Minimum edit operations ↓

### Layout Metrics

- **IoU (Intersection over Union)**: Box overlap (0-1) ↑
- **Precision**: Correct detections / total detections ↑
- **Recall**: Correct detections / total ground truth ↑
- **F1**: Harmonic mean of precision and recall ↑

## Output Example

```
OCR INTELLIGENCE BENCHMARK REPORT
============================================================

Raw_OCR
----------------------------------------
  cer                 : 0.2754
  wer                 : 0.3142
  bleu                : 0.5431
  samples             : 100

BERT
----------------------------------------
  cer                 : 0.1825
  wer                 : 0.2189
  bleu                : 0.7421
  samples             : 100

COBERT
----------------------------------------
  cer                 : 0.1543
  wer                 : 0.1897
  bleu                : 0.8123
  samples             : 100
```

