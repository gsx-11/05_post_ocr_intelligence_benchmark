"""
Training script for COBERT (Character-Oriented BERT).
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
# AdamW moved to torch.optim in newer transformers versions
from torch.optim import AdamW
from tqdm import tqdm
import argparse
import sys
from pathlib import Path
from typing import List
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import (
    load_config, setup_logging, set_seed, get_device,
    AverageMeter, ensure_dir, count_parameters,
    char_error_rate, word_error_rate, bleu_score, apply_ocr_noise
)
# Relative import for package use, absolute for standalone execution
if __name__ == '__main__':
    from cobert_model import COBERT, CharacterTokenizer
else:
    from .cobert_model import COBERT, CharacterTokenizer


class COBERTDataset(Dataset):
    """Dataset for COBERT training."""
    
    def __init__(self, texts: List[str], noisy_texts: List[str] = None,
                 tokenizer: BertTokenizer = None, char_tokenizer: CharacterTokenizer = None,
                 max_length: int = 512):
        """Initialize dataset."""
        self.texts = texts
        self.noisy_texts = noisy_texts or [apply_ocr_noise(t) for t in texts]
        self.tokenizer = tokenizer or BertTokenizer.from_pretrained('bert-base-uncased')
        self.char_tokenizer = char_tokenizer or CharacterTokenizer()
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        clean_text = self.texts[idx]
        noisy_text = self.noisy_texts[idx]
        
        # Tokenize
        clean_encoded = self.tokenizer(
            clean_text, max_length=self.max_length,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        noisy_encoded = self.tokenizer(
            noisy_text, max_length=self.max_length,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        
        # Character-level encoding
        char_ids = self.char_tokenizer.encode_batch(
            [noisy_text], self.tokenizer, self.max_length
        )[0]
        
        return {
            'input_ids': noisy_encoded['input_ids'].squeeze(),
            'char_ids': char_ids,
            'attention_mask': noisy_encoded['attention_mask'].squeeze(),
            'labels': clean_encoded['input_ids'].squeeze()
        }


class COBERTCorrector:
    """COBERT-based text correction model."""
    
    def __init__(self, model_name: str = 'bert-base-uncased',
                 char_vocab_size: int = 256, char_embedding_dim: int = 128,
                 confusion_weight: float = 2.0, device: str = 'cuda'):
        """Initialize COBERT corrector."""
        self.device = get_device(device)
        self.logger = setup_logging()
        
        self.logger.info(f"Initializing COBERT with base model: {model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.char_tokenizer = CharacterTokenizer()
        
        self.model = COBERT(
            model_name=model_name,
            char_vocab_size=char_vocab_size,
            char_embedding_dim=char_embedding_dim,
            confusion_weight=confusion_weight
        )
        self.model.to(self.device)
        
        total_params = count_parameters(self.model)
        self.logger.info(f"Model initialized with {total_params:,} parameters")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 5, learning_rate: float = 3e-5,
              warmup_steps: int = 500, output_dir: str = 'models/cobert'):
        """Train the model."""
        ensure_dir(output_dir)
        
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            self.logger.info(f"{'='*50}")
            
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            train_losses.append(train_loss)
            
            val_loss, metrics = self._validate(val_loader)
            val_losses.append(val_loss)
            
            self.logger.info(f"\nEpoch {epoch + 1} Summary:")
            self.logger.info(f"  Train Loss: {train_loss:.4f}")
            self.logger.info(f"  Val Loss: {val_loss:.4f}")
            self.logger.info(f"  CER: {metrics['cer']:.4f}")
            self.logger.info(f"  WER: {metrics['wer']:.4f}")
            self.logger.info(f"  BLEU: {metrics['bleu']:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model(f"{output_dir}/best_model.pt")
                self.logger.info(f"  → Saved best model")
            
            self.save_model(f"{output_dir}/checkpoint_epoch_{epoch+1}.pt")
        
        self.logger.info("\nTraining completed!")
        return train_losses, val_losses
    
    def _train_epoch(self, train_loader, optimizer, scheduler):
        """Train for one epoch."""
        self.model.train()
        losses = AverageMeter()
        
        for batch in tqdm(train_loader, desc="Training"):
            input_ids = batch['input_ids'].to(self.device)
            char_ids = batch['char_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            outputs = self.model(
                input_ids=input_ids,
                char_ids=char_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs['loss']
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            losses.update(loss.item(), input_ids.size(0))
        
        return losses.avg
    
    def _validate(self, val_loader):
        """Validate the model."""
        self.model.eval()
        losses = AverageMeter()
        all_preds = []
        all_refs = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                char_ids = batch['char_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    char_ids=char_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                losses.update(outputs['loss'].item(), input_ids.size(0))
                
                predictions = torch.argmax(outputs['logits'], dim=-1)
                
                for pred, label in zip(predictions, labels):
                    pred_text = self.tokenizer.decode(pred, skip_special_tokens=True)
                    label_text = self.tokenizer.decode(label[label != -100], skip_special_tokens=True)
                    all_preds.append(pred_text)
                    all_refs.append(label_text)
        
        cer = sum(char_error_rate(p, r) for p, r in zip(all_preds, all_refs)) / len(all_preds)
        wer = sum(word_error_rate(p, r) for p, r in zip(all_preds, all_refs)) / len(all_preds)
        bleu = sum(bleu_score(p, r) for p, r in zip(all_preds, all_refs)) / len(all_preds)
        
        return losses.avg, {'cer': cer, 'wer': wer, 'bleu': bleu}
    
    def correct_text(self, text: str, max_length: int = 512) -> str:
        """Correct a single text string."""
        self.model.eval()
        
        encoded = self.tokenizer(
            text, max_length=max_length,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        char_ids = self.char_tokenizer.encode_batch(
            [text], self.tokenizer, max_length
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        char_ids = char_ids.to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                char_ids=char_ids,
                attention_mask=attention_mask
            )
            predictions = torch.argmax(outputs['logits'], dim=-1)
        
        return self.tokenizer.decode(predictions[0], skip_special_tokens=True)
    
    def save_model(self, path: str):
        """Save model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'tokenizer': self.tokenizer,
            'char_tokenizer': self.char_tokenizer
        }, path)
    
    def load_model(self, path: str):
        """Load model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.tokenizer = checkpoint['tokenizer']
        self.char_tokenizer = checkpoint['char_tokenizer']
        self.logger.info(f"Model loaded from {path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train COBERT')
    parser.add_argument('--config', type=str, default='shared/config.yaml')
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--val_data', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='models/cobert')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    # Load data (placeholder)
    train_texts = []
    val_texts = []
    
    # Create datasets
    from typing import List  # Add import
    train_dataset = COBERTDataset(train_texts)
    val_dataset = COBERTDataset(val_texts)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    # Train
    corrector = COBERTCorrector()
    corrector.train(train_loader, val_loader, epochs=args.epochs, output_dir=args.output_dir)


if __name__ == '__main__':
    main()

