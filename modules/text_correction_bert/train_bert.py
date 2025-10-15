"""
Training script for BERT-based OCR text correction.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertForMaskedLM, get_linear_schedule_with_warmup
# AdamW moved to torch.optim in newer transformers versions
from torch.optim import AdamW
from tqdm import tqdm
import argparse
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import (
    load_config, setup_logging, set_seed, get_device,
    AverageMeter, format_time, ensure_dir, count_parameters,
    char_error_rate, word_error_rate, bleu_score
)
# Relative import for package use, absolute for standalone execution
if __name__ == '__main__':
    from dataset import create_dataloaders
else:
    from .dataset import create_dataloaders
import time


class BERTCorrector:
    """BERT-based text correction model."""
    
    def __init__(self, model_name: str = 'bert-base-uncased', device: str = 'cuda'):
        """
        Initialize BERT corrector.
        
        Args:
            model_name: Pre-trained BERT model name
            device: Device to use (cuda/cpu)
        """
        self.device = get_device(device)
        self.logger = setup_logging()
        
        self.logger.info(f"Loading model: {model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        self.logger.info(f"Model loaded with {count_parameters(self.model):,} parameters")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 5, learning_rate: float = 3e-5,
              warmup_steps: int = 500, output_dir: str = 'models/bert'):
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
            output_dir: Directory to save model
        """
        ensure_dir(output_dir)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            self.logger.info(f"{'='*50}")
            
            # Train
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            train_losses.append(train_loss)
            
            # Validate
            val_loss, metrics = self._validate(val_loader)
            val_losses.append(val_loss)
            
            self.logger.info(f"\nEpoch {epoch + 1} Summary:")
            self.logger.info(f"  Train Loss: {train_loss:.4f}")
            self.logger.info(f"  Val Loss: {val_loss:.4f}")
            self.logger.info(f"  CER: {metrics['cer']:.4f}")
            self.logger.info(f"  WER: {metrics['wer']:.4f}")
            self.logger.info(f"  BLEU: {metrics['bleu']:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model(f"{output_dir}/best_model.pt")
                self.logger.info(f"  → Saved best model (val_loss: {val_loss:.4f})")
            
            # Save checkpoint
            self.save_model(f"{output_dir}/checkpoint_epoch_{epoch+1}.pt")
        
        self.logger.info("\nTraining completed!")
        return train_losses, val_losses
    
    def _train_epoch(self, train_loader: DataLoader, optimizer, scheduler) -> float:
        """Train for one epoch."""
        self.model.train()
        losses = AverageMeter()
        
        progress_bar = tqdm(train_loader, desc="Training")
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            # Update metrics
            losses.update(loss.item(), input_ids.size(0))
            progress_bar.set_postfix({'loss': losses.avg})
        
        return losses.avg
    
    def _validate(self, val_loader: DataLoader):
        """Validate the model."""
        self.model.eval()
        losses = AverageMeter()
        
        all_predictions = []
        all_references = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
                losses.update(loss.item(), input_ids.size(0))
                
                # Get predictions
                predictions = torch.argmax(outputs.logits, dim=-1)
                
                # Decode for metrics
                for pred, label in zip(predictions, labels):
                    pred_text = self.tokenizer.decode(pred, skip_special_tokens=True)
                    label_text = self.tokenizer.decode(label[label != -100], skip_special_tokens=True)
                    all_predictions.append(pred_text)
                    all_references.append(label_text)
        
        # Calculate metrics
        cer = sum(char_error_rate(p, r) for p, r in zip(all_predictions, all_references)) / len(all_predictions)
        wer = sum(word_error_rate(p, r) for p, r in zip(all_predictions, all_references)) / len(all_predictions)
        bleu = sum(bleu_score(p, r) for p, r in zip(all_predictions, all_references)) / len(all_predictions)
        
        metrics = {
            'cer': cer,
            'wer': wer,
            'bleu': bleu
        }
        
        return losses.avg, metrics
    
    def correct_text(self, text: str, max_length: int = 512) -> str:
        """
        Correct a single text string.
        
        Args:
            text: Input text to correct
            max_length: Maximum sequence length
            
        Returns:
            Corrected text
        """
        self.model.eval()
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)
        
        # Decode
        corrected_text = self.tokenizer.decode(predictions[0], skip_special_tokens=True)
        return corrected_text
    
    def save_model(self, path: str):
        """Save model to file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'tokenizer': self.tokenizer
        }, path)
    
    def load_model(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.tokenizer = checkpoint['tokenizer']
        self.logger.info(f"Model loaded from {path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train BERT for OCR text correction')
    parser.add_argument('--config', type=str, default='shared/config.yaml', help='Config file')
    parser.add_argument('--train_data', type=str, required=True, help='Training data file')
    parser.add_argument('--val_data', type=str, required=True, help='Validation data file')
    parser.add_argument('--output_dir', type=str, default='models/bert', help='Output directory')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-5, help='Learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load config
    config = load_config(args.config)
    
    # Load data (implement your data loading here)
    # For now, using placeholder
    train_texts = []  # Load from args.train_data
    val_texts = []    # Load from args.val_data
    
    # Create dataloaders
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    train_loader, val_loader = create_dataloaders(
        train_texts, val_texts,
        tokenizer=tokenizer,
        batch_size=args.batch_size
    )
    
    # Initialize model
    corrector = BERTCorrector(device=config['device'])
    
    # Train
    train_losses, val_losses = corrector.train(
        train_loader, val_loader,
        epochs=args.epochs,
        learning_rate=args.lr,
        output_dir=args.output_dir
    )
    
    print(f"\nTraining completed! Model saved to {args.output_dir}")


if __name__ == '__main__':
    main()

