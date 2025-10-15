"""
Dataset class for BERT text correction training.
"""

import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer
from typing import List, Dict, Tuple
import random
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import apply_ocr_noise


class TextCorrectionDataset(Dataset):
    """Dataset for OCR text correction."""
    
    def __init__(self, texts: List[str], noisy_texts: List[str] = None,
                 tokenizer: BertTokenizer = None, max_length: int = 512,
                 mask_probability: float = 0.15, augment: bool = False):
        """
        Initialize dataset.
        
        Args:
            texts: List of clean text strings
            noisy_texts: Optional list of noisy text strings (if None, will be generated)
            tokenizer: BERT tokenizer
            max_length: Maximum sequence length
            mask_probability: Probability of masking tokens
            augment: Apply additional augmentation
        """
        self.texts = texts
        self.noisy_texts = noisy_texts
        self.tokenizer = tokenizer or BertTokenizer.from_pretrained('bert-base-uncased')
        self.max_length = max_length
        self.mask_probability = mask_probability
        self.augment = augment
        
        # Generate noisy texts if not provided
        if self.noisy_texts is None:
            self.noisy_texts = [apply_ocr_noise(text) for text in texts]
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training example.
        
        Returns:
            Dictionary with input_ids, attention_mask, labels
        """
        clean_text = self.texts[idx]
        noisy_text = self.noisy_texts[idx]
        
        # Tokenize clean and noisy texts
        clean_encoded = self.tokenizer(
            clean_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        noisy_encoded = self.tokenizer(
            noisy_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Input is noisy text, labels are clean tokens
        input_ids = noisy_encoded['input_ids'].squeeze()
        attention_mask = noisy_encoded['attention_mask'].squeeze()
        labels = clean_encoded['input_ids'].squeeze()
        
        # Mask tokens in input for MLM training
        if self.augment:
            input_ids, labels = self._mask_tokens(input_ids, labels)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
    
    def _mask_tokens(self, inputs: torch.Tensor, 
                     labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare masked tokens for masked language modeling.
        
        Args:
            inputs: Input token IDs
            labels: Target token IDs
            
        Returns:
            Masked inputs and corresponding labels
        """
        # Clone labels
        labels = labels.clone()
        
        # Create random mask
        probability_matrix = torch.full(inputs.shape, self.mask_probability)
        
        # Don't mask special tokens
        special_tokens_mask = self.tokenizer.get_special_tokens_mask(
            inputs.tolist(), already_has_special_tokens=True
        )
        probability_matrix.masked_fill_(
            torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0
        )
        
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        # Only compute loss on masked tokens
        labels[~masked_indices] = -100
        
        # 80% of the time, replace with [MASK]
        indices_replaced = torch.bernoulli(torch.full(inputs.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.tokenizer.mask_token_id
        
        # 10% of the time, replace with random token
        indices_random = torch.bernoulli(torch.full(inputs.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), inputs.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]
        
        # The rest of the time (10%) keep the original token
        
        return inputs, labels


def create_dataloaders(train_texts: List[str], val_texts: List[str],
                      train_noisy: List[str] = None, val_noisy: List[str] = None,
                      tokenizer: BertTokenizer = None, batch_size: int = 8,
                      max_length: int = 512, num_workers: int = 4):
    """
    Create train and validation dataloaders.
    
    Args:
        train_texts: Training clean texts
        val_texts: Validation clean texts
        train_noisy: Optional training noisy texts
        val_noisy: Optional validation noisy texts
        tokenizer: BERT tokenizer
        batch_size: Batch size
        max_length: Maximum sequence length
        num_workers: Number of data loading workers
        
    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader
    
    train_dataset = TextCorrectionDataset(
        train_texts, train_noisy, tokenizer, max_length, augment=True
    )
    
    val_dataset = TextCorrectionDataset(
        val_texts, val_noisy, tokenizer, max_length, augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

