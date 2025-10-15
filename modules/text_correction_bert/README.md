# BERT Text Correction Module

BERT-based model for correcting OCR errors in text.

## Features

- Fine-tuned BERT for masked language modeling on OCR data
- Automatic OCR noise generation
- Character Error Rate (CER), Word Error Rate (WER), and BLEU metrics
- Checkpoint saving and loading

## Usage

### Training

```python
from modules.text_correction_bert import BERTCorrector, create_dataloaders

# Prepare data
train_texts = ["clean text 1", "clean text 2", ...]
val_texts = ["validation text 1", ...]

# Create dataloaders
train_loader, val_loader = create_dataloaders(
    train_texts, val_texts, batch_size=8
)

# Train model
corrector = BERTCorrector()
train_losses, val_losses = corrector.train(
    train_loader, val_loader, epochs=5
)
```

### Inference

```python
from modules.text_correction_bert import BERTCorrector

# Load trained model
corrector = BERTCorrector()
corrector.load_model('models/bert/best_model.pt')

# Correct text
noisy_text = "The qu1ck br0wn f0x jumps"
corrected = corrector.correct_text(noisy_text)
print(corrected)  # "The quick brown fox jumps"
```

### Command Line

```bash
python train_bert.py \
    --train_data data/train.txt \
    --val_data data/val.txt \
    --output_dir models/bert \
    --epochs 5 \
    --batch_size 8
```

## Model Architecture

- Base: `bert-base-uncased` (110M parameters)
- Task: Masked Language Modeling (MLM)
- Input: Noisy OCR text
- Output: Corrected clean text

## Metrics

- **CER (Character Error Rate)**: Lower is better
- **WER (Word Error Rate)**: Lower is better
- **BLEU**: Higher is better (0-1 scale)

