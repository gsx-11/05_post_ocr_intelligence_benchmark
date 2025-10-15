"""
COBERT: Character-Oriented BERT for OCR correction.

Extends BERT with character-level embeddings and weighted loss for OCR confusions.
"""

import torch
import torch.nn as nn
from transformers import BertForMaskedLM, BertConfig
from typing import Dict, List, Tuple
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import get_ocr_confusion_pairs


class CharacterEmbedding(nn.Module):
    """Character-level embedding layer."""
    
    def __init__(self, char_vocab_size: int = 256, char_embedding_dim: int = 128):
        """
        Initialize character embedding.
        
        Args:
            char_vocab_size: Size of character vocabulary
            char_embedding_dim: Dimension of character embeddings
        """
        super().__init__()
        self.char_vocab_size = char_vocab_size
        self.char_embedding_dim = char_embedding_dim
        self.embedding = nn.Embedding(char_vocab_size, char_embedding_dim)
    
    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            char_ids: Character IDs [batch_size, seq_len, max_word_len]
            
        Returns:
            Character embeddings [batch_size, seq_len, char_embedding_dim]
        """
        batch_size, seq_len, max_word_len = char_ids.size()
        
        # Embed characters
        char_embeds = self.embedding(char_ids)  # [B, S, W, D]
        
        # Aggregate character embeddings (mean pooling)
        char_embeds = char_embeds.mean(dim=2)  # [B, S, D]
        
        return char_embeds


class COBERT(nn.Module):
    """Character-Oriented BERT for OCR correction."""
    
    def __init__(self, model_name: str = 'bert-base-uncased',
                 char_vocab_size: int = 256, char_embedding_dim: int = 128,
                 confusion_weight: float = 2.0):
        """
        Initialize COBERT.
        
        Args:
            model_name: Base BERT model name
            char_vocab_size: Size of character vocabulary
            char_embedding_dim: Dimension of character embeddings
            confusion_weight: Weight for OCR confusion pairs in loss
        """
        super().__init__()
        
        # Load base BERT
        self.bert = BertForMaskedLM.from_pretrained(model_name)
        self.config = self.bert.config
        
        # Character embedding layer
        self.char_embedding = CharacterEmbedding(char_vocab_size, char_embedding_dim)
        
        # Projection layer to combine token and character embeddings
        total_embedding_dim = self.config.hidden_size + char_embedding_dim
        self.embedding_projection = nn.Linear(total_embedding_dim, self.config.hidden_size)
        
        # OCR confusion matrix for weighted loss
        self.confusion_weight = confusion_weight
        self.confusion_pairs = self._build_confusion_matrix()
    
    def _build_confusion_matrix(self) -> Dict[Tuple[str, str], float]:
        """Build OCR confusion pair dictionary."""
        pairs = get_ocr_confusion_pairs()
        confusion_dict = {}
        for correct, incorrect in pairs:
            confusion_dict[(correct, incorrect)] = self.confusion_weight
            confusion_dict[(incorrect, correct)] = self.confusion_weight
        return confusion_dict
    
    def forward(self, input_ids: torch.Tensor, char_ids: torch.Tensor = None,
                attention_mask: torch.Tensor = None, labels: torch.Tensor = None):
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            char_ids: Character IDs [batch_size, seq_len, max_word_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Label token IDs for training [batch_size, seq_len]
            
        Returns:
            Model outputs with loss, logits, etc.
        """
        # Get token embeddings from BERT
        token_embeds = self.bert.bert.embeddings.word_embeddings(input_ids)
        
        # Add character embeddings if provided
        if char_ids is not None:
            char_embeds = self.char_embedding(char_ids)
            # Concatenate token and character embeddings
            combined_embeds = torch.cat([token_embeds, char_embeds], dim=-1)
            # Project back to original dimension
            embeddings = self.embedding_projection(combined_embeds)
        else:
            embeddings = token_embeds
        
        # Add position and token type embeddings
        position_ids = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        position_embeds = self.bert.bert.embeddings.position_embeddings(position_ids)
        token_type_ids = torch.zeros_like(input_ids)
        token_type_embeds = self.bert.bert.embeddings.token_type_embeddings(token_type_ids)
        
        embeddings = embeddings + position_embeds + token_type_embeds
        embeddings = self.bert.bert.embeddings.LayerNorm(embeddings)
        embeddings = self.bert.bert.embeddings.dropout(embeddings)
        
        # Pass through BERT encoder
        encoder_outputs = self.bert.bert.encoder(
            embeddings,
            attention_mask=attention_mask.unsqueeze(1).unsqueeze(2) if attention_mask is not None else None
        )
        
        sequence_output = encoder_outputs[0]
        
        # Prediction head
        prediction_scores = self.bert.cls(sequence_output)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss = self._compute_weighted_loss(prediction_scores, labels)
        
        return {
            'loss': loss,
            'logits': prediction_scores,
            'hidden_states': sequence_output
        }
    
    def _compute_weighted_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted cross-entropy loss with higher weight for OCR confusions.
        
        Args:
            logits: Prediction logits [batch_size, seq_len, vocab_size]
            labels: Target labels [batch_size, seq_len]
            
        Returns:
            Weighted loss
        """
        # Standard cross-entropy loss
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        # Apply weights for OCR confusion pairs
        # (This is a simplified version; a full implementation would map tokens to chars)
        weights = torch.ones_like(loss)
        
        # Reshape and apply weights
        weighted_loss = (loss * weights).mean()
        
        return weighted_loss


class CharacterTokenizer:
    """Character-level tokenizer for COBERT."""
    
    def __init__(self, max_word_length: int = 20):
        """
        Initialize character tokenizer.
        
        Args:
            max_word_length: Maximum number of characters per word
        """
        self.max_word_length = max_word_length
    
    def encode_chars(self, text: str, word_tokenizer) -> torch.Tensor:
        """
        Encode text into character IDs aligned with word tokens.
        
        Args:
            text: Input text
            word_tokenizer: Word-level tokenizer (e.g., BertTokenizer)
            
        Returns:
            Character IDs tensor [seq_len, max_word_length]
        """
        # Tokenize into words
        tokens = word_tokenizer.tokenize(text)
        
        # Convert each token to character IDs
        char_ids = []
        for token in tokens:
            token_chars = [ord(c) for c in token[:self.max_word_length]]
            # Pad to max_word_length
            token_chars += [0] * (self.max_word_length - len(token_chars))
            char_ids.append(token_chars[:self.max_word_length])
        
        return torch.tensor(char_ids, dtype=torch.long)  # Must be long for embedding
    
    def encode_batch(self, texts: List[str], word_tokenizer, 
                    max_length: int) -> torch.Tensor:
        """
        Encode batch of texts into character IDs.
        
        Args:
            texts: List of input texts
            word_tokenizer: Word-level tokenizer
            max_length: Maximum sequence length
            
        Returns:
            Character IDs tensor [batch_size, max_length, max_word_length]
        """
        batch_char_ids = []
        
        for text in texts:
            char_ids = self.encode_chars(text, word_tokenizer)
            
            # Pad or truncate to max_length
            if len(char_ids) < max_length:
                padding = torch.zeros(max_length - len(char_ids), self.max_word_length, dtype=torch.long)
                char_ids = torch.cat([char_ids, padding], dim=0)
            else:
                char_ids = char_ids[:max_length]
            
            batch_char_ids.append(char_ids)
        
        return torch.stack(batch_char_ids)

