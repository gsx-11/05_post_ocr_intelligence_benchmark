#!/usr/bin/env python
"""
Demo: Metrics Calculation
Demonstrates all available metrics without requiring trained models.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from shared import (
    char_error_rate, word_error_rate, bleu_score, levenshtein,
    iou, precision_at_iou, recall_at_iou, f1_score
)

print("\n" + "="*70)
print("DEMO: All Available Metrics")
print("="*70 + "\n")

# Text Metrics Demo
print("📝 TEXT METRICS")
print("-" * 70)

text_pairs = [
    ("The quick brown fox", "The quick brown fox"),  # Perfect match
    ("Th3 qu1ck br0wn f0x", "The quick brown fox"),  # OCR errors
    ("Hello world", "Hello earth"),                   # Word difference
]

for noisy, clean in text_pairs:
    print(f"\nNoisy:  '{noisy}'")
    print(f"Clean:  '{clean}'")
    print(f"  CER:         {char_error_rate(noisy, clean):.4f}")
    print(f"  WER:         {word_error_rate(noisy, clean):.4f}")
    print(f"  BLEU:        {bleu_score(noisy, clean):.4f}")
    print(f"  Levenshtein: {levenshtein(noisy, clean)}")

# Layout Metrics Demo
print("\n\n📐 LAYOUT METRICS (Bounding Boxes)")
print("-" * 70)

# Example bounding boxes [x1, y1, x2, y2]
box_pairs = [
    ([10, 10, 100, 100], [10, 10, 100, 100]),    # Perfect overlap
    ([10, 10, 100, 100], [50, 50, 150, 150]),    # Partial overlap
    ([10, 10, 100, 100], [200, 200, 300, 300]),  # No overlap
]

for box1, box2 in box_pairs:
    iou_score = iou(box1, box2)
    print(f"\nBox 1: {box1}")
    print(f"Box 2: {box2}")
    print(f"  IoU: {iou_score:.4f}")

# Multi-box metrics
print("\n\n📊 MULTI-BOX METRICS")
print("-" * 70)

predicted_boxes = [
    np.array([10, 10, 100, 100]),
    np.array([120, 20, 200, 80]),
    np.array([50, 150, 150, 250])
]

ground_truth_boxes = [
    np.array([12, 12, 98, 98]),
    np.array([118, 22, 198, 82]),
    np.array([200, 200, 300, 300])  # This one doesn't match
]

prec = precision_at_iou(predicted_boxes, ground_truth_boxes, iou_threshold=0.5)
rec = recall_at_iou(predicted_boxes, ground_truth_boxes, iou_threshold=0.5)
f1 = f1_score(prec, rec)

print(f"\nPredicted boxes: {len(predicted_boxes)}")
print(f"Ground truth boxes: {len(ground_truth_boxes)}")
print(f"  Precision @ IoU=0.5: {prec:.4f}")
print(f"  Recall @ IoU=0.5:    {rec:.4f}")
print(f"  F1 Score:             {f1:.4f}")

# Metrics Summary
print("\n\n📋 METRICS SUMMARY")
print("-" * 70)
print("""
Text Metrics (Lower is Better):
  • CER (Character Error Rate): Character-level edit distance
  • WER (Word Error Rate): Word-level edit distance
  • Levenshtein Distance: Minimum number of edits

Text Metrics (Higher is Better):
  • BLEU Score: Translation/correction quality (0-1)

Layout Metrics (Higher is Better):
  • IoU (Intersection over Union): Box overlap (0-1)
  • Precision: Correct detections / Total detections
  • Recall: Correct detections / Total ground truth
  • F1 Score: Harmonic mean of precision and recall
""")

print("\n" + "="*70)
print("Demo completed! 🎉")
print("="*70 + "\n")

