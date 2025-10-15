#!/usr/bin/env python
"""
Demo: Synthetic OCR Noise Generation
Shows how to generate OCR-like noise for training data augmentation.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from shared import apply_ocr_noise, get_ocr_confusion_pairs

print("\n" + "="*70)
print("DEMO: Synthetic OCR Noise Generation")
print("="*70 + "\n")

# Show OCR confusion pairs
print("🔤 Common OCR Confusion Pairs:")
print("-" * 70)
confusion_pairs = get_ocr_confusion_pairs()
print(f"Total confusion pairs: {len(confusion_pairs)}\n")
print("Examples:")
for correct, incorrect in confusion_pairs[:10]:
    print(f"  '{correct}' ↔ '{incorrect}'")

# Generate noisy text
print("\n\n🎲 Generating Noisy Text:")
print("-" * 70)

clean_texts = [
    "The quick brown fox jumps over the lazy dog",
    "Machine learning is transforming the world",
    "Artificial intelligence has many applications",
    "Deep neural networks are powerful models",
    "Natural language processing enables communication"
]

print("\nClean Text → Noisy Text (15% noise probability):\n")
for clean in clean_texts:
    noisy = apply_ocr_noise(clean, noise_prob=0.15)
    print(f"  ✓ {clean}")
    print(f"  ✗ {noisy}")
    print()

# Different noise levels
print("\n📊 Different Noise Levels:")
print("-" * 70)

sample_text = "Hello World! This is a test of OCR correction."
noise_levels = [0.05, 0.10, 0.15, 0.20, 0.30]

print(f"\nOriginal: {sample_text}\n")
for prob in noise_levels:
    noisy = apply_ocr_noise(sample_text, noise_prob=prob)
    print(f"Noise {int(prob*100):2d}%: {noisy}")

# Training data generation example
print("\n\n💾 Generating Training Data:")
print("-" * 70)

training_samples = []
for clean in clean_texts:
    # Generate multiple noisy versions
    for _ in range(3):
        noisy = apply_ocr_noise(clean, noise_prob=0.15)
        training_samples.append({
            'clean': clean,
            'noisy': noisy
        })

print(f"\nGenerated {len(training_samples)} training pairs from {len(clean_texts)} clean texts")
print("\nFirst 5 examples:")
for i, sample in enumerate(training_samples[:5], 1):
    print(f"\n{i}. Clean: {sample['clean']}")
    print(f"   Noisy: {sample['noisy']}")

# Save example
print("\n\n💾 Saving training data...")
import json
output_file = 'data/sample/synthetic_training_data.json'
Path('data/sample').mkdir(parents=True, exist_ok=True)

with open(output_file, 'w') as f:
    json.dump(training_samples, f, indent=2)

print(f"✅ Saved to {output_file}")
print(f"   Total samples: {len(training_samples)}")

print("\n" + "="*70)
print("Demo completed! 🎉")
print("="*70 + "\n")

