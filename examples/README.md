# 🎯 Examples & Demos

This directory contains demonstration scripts that show how to use the Post-OCR Intelligence Benchmark without requiring trained models or large datasets.

## 📋 Available Demos

### 1. **demo_metrics.py** - All Available Metrics

Demonstrates all evaluation metrics:
- Text metrics (CER, WER, BLEU, Levenshtein)
- Layout metrics (IoU, Precision, Recall, F1)
- Multi-box evaluation

```bash
python examples/demo_metrics.py
```

**What you'll learn:**
- How to calculate text error rates
- How to measure bounding box quality
- When to use each metric

---

### 2. **demo_synthetic_noise.py** - Data Augmentation

Shows how to generate synthetic OCR noise for training:
- OCR confusion pairs (O↔0, I↔l, etc.)
- Configurable noise levels
- Training data generation

```bash
python examples/demo_synthetic_noise.py
```

**Output:**
- Creates `data/sample/synthetic_training_data.json`
- Shows noise at different levels (5%, 10%, 15%, etc.)

**What you'll learn:**
- How to augment training data
- Common OCR error patterns
- How to control noise levels

---

### 3. **demo_evaluation.py** - Benchmarking System

Demonstrates the complete evaluation framework:
- Comparing multiple models
- Calculating improvement percentages
- Generating reports

```bash
python examples/demo_evaluation.py
```

**Output:**
- `outputs/demo_results.json` - Raw metrics
- `outputs/demo_report.txt` - Formatted report
- `outputs/demo_comparison.csv` - Comparison table

**What you'll learn:**
- How to benchmark models
- How to compare performance
- How to interpret results

---

## 🚀 Quick Start

Run all demos in sequence:

```bash
python examples/demo_metrics.py
python examples/demo_synthetic_noise.py
python examples/demo_evaluation.py
```

Or use the interactive menu:

```bash
./quickstart.sh
# Select option 2: Run Demo Scripts
```

---

## 📊 Sample Output

### Metrics Demo
```
📝 TEXT METRICS
Noisy:  'Th3 qu1ck br0wn f0x'
Clean:  'The quick brown fox'
  CER:         0.2105
  WER:         1.0000
  BLEU:        0.0000
  Levenshtein: 4
```

### Evaluation Demo
```
📊 Comparing Models...

              cer       wer      bleu
Raw_OCR    0.1061    0.6533    0.0850
BERT       0.0000    0.0000    1.0000
COBERT     0.0000    0.0000    1.0000

📈 Improvement Summary:
  BERT CER Improvement:   100.0%
  COBERT CER Improvement: 100.0%
```

---

## 🎓 Use Cases

### For Learning
- Understand OCR evaluation metrics
- Learn about data augmentation
- See how benchmarking works

### For Development
- Test evaluation code without models
- Generate synthetic training data
- Validate metric calculations

### For Demonstration
- Show project capabilities
- Demonstrate without GPU/models
- Create example outputs

---

## 🔧 Customization

### Modify Noise Level
```python
# In demo_synthetic_noise.py
noisy = apply_ocr_noise(clean, noise_prob=0.20)  # 20% noise
```

### Add Custom Texts
```python
# In demo_evaluation.py
custom_texts = [
    "Your custom text here",
    "Another example"
]
```

### Change Metrics
```python
# In demo_metrics.py
from shared import your_custom_metric
result = your_custom_metric(prediction, reference)
```

---

## 📝 Next Steps

After running the demos:

1. **Try with real data** - Use actual OCR outputs
2. **Train models** - Follow the training guides
3. **Customize metrics** - Add your own evaluation criteria
4. **Build on examples** - Create your own demos

---

## 🆘 Troubleshooting

### Import Errors
Make sure you're in the project root:
```bash
cd /path/to/post_ocr_intelligence_benchmark
python examples/demo_metrics.py
```

### Missing Dependencies
Install required packages:
```bash
pip install -r requirements.txt
```

### Output Directory Errors
Create the outputs directory:
```bash
mkdir -p outputs
```

---

## 📚 Related Documentation

- [Main README](../README.md) - Complete documentation
- [NEXT_STEPS.md](../NEXT_STEPS.md) - What to do next
- [Module READMEs](../modules/) - Detailed module docs

---

**Happy experimenting! 🎉**

