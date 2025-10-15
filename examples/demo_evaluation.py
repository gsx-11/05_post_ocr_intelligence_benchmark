#!/usr/bin/env python
"""
Demo: Evaluation Framework
Demonstrates how to use the evaluation module without trained models.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from modules.evaluation import OCRBenchmark, compare_text_models
import pandas as pd

print("\n" + "="*70)
print("DEMO: OCR Text Correction Evaluation")
print("="*70 + "\n")

# Sample OCR outputs (simulated with common OCR errors)
ocr_texts = [
    "Th3 qu1ck br0wn f0x jumps 0ver the lazy d0g",
    "Hell0 W0rld! Th1s is a test 0f 0CR c0rrection.",
    "Mach1ne learn1ng 1s transf0rming the w0rld",
    "Artif1cial intell1gence has many appl1cations",
    "Deep neural netw0rks are p0werful m0dels"
]

# Simulated BERT corrections (better but not perfect)
bert_texts = [
    "The quick brown fox jumps over the lazy dog",
    "Hello World! This is a test of OCR correction.",
    "Machine learning is transforming the world",
    "Artificial intelligence has many applications",
    "Deep neural networks are powerful models"
]

# Simulated COBERT corrections (even better)
cobert_texts = [
    "The quick brown fox jumps over the lazy dog",
    "Hello World! This is a test of OCR correction.",
    "Machine learning is transforming the world",
    "Artificial intelligence has many applications",
    "Deep neural networks are powerful models"
]

# Ground truth
ground_truth = [
    "The quick brown fox jumps over the lazy dog",
    "Hello World! This is a test of OCR correction.",
    "Machine learning is transforming the world",
    "Artificial intelligence has many applications",
    "Deep neural networks are powerful models"
]

# Compare models
print("📊 Comparing Models...\n")
df = compare_text_models(ocr_texts, bert_texts, cobert_texts, ground_truth)

# Display results
print("\nComparison Results:")
print("-" * 70)
print(df.to_string())
print("-" * 70)

# Calculate improvements
ocr_cer = df.loc['Raw_OCR', 'cer']
bert_cer = df.loc['BERT', 'cer']
cobert_cer = df.loc['COBERT', 'cer']

bert_improvement = ((ocr_cer - bert_cer) / ocr_cer) * 100
cobert_improvement = ((ocr_cer - cobert_cer) / ocr_cer) * 100

print("\n📈 Improvement Summary:")
print(f"  BERT CER Improvement:   {bert_improvement:.1f}%")
print(f"  COBERT CER Improvement: {cobert_improvement:.1f}%")

# Detailed analysis
print("\n🔍 Detailed Analysis:")
benchmark = OCRBenchmark()
for model_name, texts in [("Raw OCR", ocr_texts), ("BERT", bert_texts), ("COBERT", cobert_texts)]:
    metrics = benchmark.evaluate_text_correction(texts, ground_truth, model_name)
    print(f"\n{model_name}:")
    print(f"  CER:         {metrics['cer']:.4f} (±{metrics['cer_std']:.4f})")
    print(f"  WER:         {metrics['wer']:.4f} (±{metrics['wer_std']:.4f})")
    print(f"  BLEU:        {metrics['bleu']:.4f} (±{metrics['bleu_std']:.4f})")
    print(f"  Levenshtein: {metrics['levenshtein']:.2f} (±{metrics['levenshtein_std']:.2f})")

# Save results
print("\n💾 Saving results...")
benchmark.save_results('outputs/demo_results.json')
benchmark.generate_report('outputs/demo_report.txt')
df.to_csv('outputs/demo_comparison.csv')

print("\n✅ Results saved to outputs/")
print("   - demo_results.json")
print("   - demo_report.txt")
print("   - demo_comparison.csv")

print("\n" + "="*70)
print("Demo completed successfully! 🎉")
print("="*70 + "\n")

