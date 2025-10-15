"""
Shared utility functions for the OCR intelligence benchmark.
"""

import os
import yaml
import json
import random
import numpy as np
import torch
from typing import Dict, Any, List, Tuple
from pathlib import Path
import logging


def setup_logging(log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_file: Optional log file path
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(__name__)
    logger.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: str = "shared/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save config file
    """
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = None) -> torch.device:
    """
    Get PyTorch device (cuda/mps/cpu).
    
    Args:
        device: Device string ('cuda', 'mps', 'cpu', or None for auto)
        
    Returns:
        PyTorch device
    """
    if device is None:
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    return torch.device(device)


def save_json(data: Any, filepath: str):
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Output file path
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> Any:
    """
    Load data from JSON file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def ensure_dir(directory: str):
    """
    Ensure directory exists, create if not.
    
    Args:
        directory: Directory path
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count total number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison (lowercase, strip whitespace).
    
    Args:
        text: Input text
        
    Returns:
        Normalized text
    """
    return ' '.join(text.lower().strip().split())


def split_dataset(data: List, train_ratio: float = 0.8, 
                  val_ratio: float = 0.1, seed: int = 42) -> Tuple[List, List, List]:
    """
    Split dataset into train/val/test sets.
    
    Args:
        data: Dataset to split
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        seed: Random seed
        
    Returns:
        Tuple of (train, val, test) datasets
    """
    set_seed(seed)
    
    n = len(data)
    indices = list(range(n))
    random.shuffle(indices)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_data = [data[i] for i in indices[:train_end]]
    val_data = [data[i] for i in indices[train_end:val_end]]
    test_data = [data[i] for i in indices[val_end:]]
    
    return train_data, val_data, test_data


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_ocr_confusion_pairs() -> List[Tuple[str, str]]:
    """
    Get common OCR character confusion pairs.
    
    Returns:
        List of (correct, incorrect) character pairs
    """
    return [
        ('O', '0'), ('0', 'O'),
        ('I', 'l'), ('l', 'I'), ('1', 'I'), ('I', '1'),
        ('S', '5'), ('5', 'S'),
        ('Z', '2'), ('2', 'Z'),
        ('B', '8'), ('8', 'B'),
        ('G', '6'), ('6', 'G'),
        ('q', 'g'), ('g', 'q'),
        ('m', 'rn'), ('rn', 'm'),
        ('vv', 'w'), ('w', 'vv'),
        ('cl', 'd'), ('d', 'cl'),
    ]


def apply_ocr_noise(text: str, noise_prob: float = 0.15) -> str:
    """
    Apply OCR-like noise to clean text.
    
    Args:
        text: Clean input text
        noise_prob: Probability of applying noise to each character
        
    Returns:
        Noisy text
    """
    confusion_pairs = get_ocr_confusion_pairs()
    chars = list(text)
    
    for i in range(len(chars)):
        if random.random() < noise_prob:
            # Find applicable confusion pairs
            applicable = [pair for pair in confusion_pairs if pair[0] == chars[i]]
            if applicable:
                chars[i] = random.choice(applicable)[1]
    
    return ''.join(chars)

