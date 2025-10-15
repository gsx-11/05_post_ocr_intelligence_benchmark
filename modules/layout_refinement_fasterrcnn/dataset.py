"""
Dataset for Faster R-CNN text detection/refinement.
"""

import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
import json


class TextDetectionDataset(Dataset):
    """Dataset for text detection and bounding box refinement."""
    
    def __init__(self, image_paths: List[str], annotations: List[Dict],
                 transforms=None):
        """
        Initialize dataset.
        
        Args:
            image_paths: List of image file paths
            annotations: List of annotation dictionaries with 'boxes' and 'labels'
            transforms: Optional albumentations transforms
        """
        self.image_paths = image_paths
        self.annotations = annotations
        self.transforms = transforms
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get a single sample.
        
        Returns:
            image: Tensor of shape [C, H, W]
            target: Dictionary with 'boxes', 'labels', 'image_id'
        """
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get annotations
        annotation = self.annotations[idx]
        boxes = np.array(annotation['boxes'], dtype=np.float32)
        labels = np.array(annotation.get('labels', [1] * len(boxes)), dtype=np.int64)
        
        # Apply transforms if provided
        if self.transforms:
            transformed = self.transforms(image=image, bboxes=boxes, labels=labels)
            image = transformed['image']
            boxes = np.array(transformed['bboxes'], dtype=np.float32)
            labels = np.array(transformed['labels'], dtype=np.int64)
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Handle empty boxes
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx])
        }
        
        return image, target


def collate_fn(batch):
    """Custom collate function for Faster R-CNN."""
    return tuple(zip(*batch))


def load_annotations_from_json(json_path: str) -> List[Dict]:
    """
    Load annotations from JSON file.
    
    Args:
        json_path: Path to JSON annotation file
        
    Returns:
        List of annotation dictionaries
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def convert_ocr_to_annotations(ocr_results: List[Dict]) -> Dict:
    """
    Convert OCR results to Faster R-CNN annotation format.
    
    Args:
        ocr_results: List of OCR detections with 'bbox' key
        
    Returns:
        Annotation dictionary
    """
    boxes = []
    labels = []
    
    for result in ocr_results:
        bbox = result['bbox']
        
        # Convert [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] to [x1, y1, x2, y2]
        if isinstance(bbox, (list, np.ndarray)):
            bbox = np.array(bbox)
            if bbox.shape == (4, 2):
                x_coords = bbox[:, 0]
                y_coords = bbox[:, 1]
                x1, y1 = x_coords.min(), y_coords.min()
                x2, y2 = x_coords.max(), y_coords.max()
                boxes.append([x1, y1, x2, y2])
            else:
                boxes.append(bbox[:4])
        
        labels.append(1)  # Class 1 for text
    
    return {
        'boxes': boxes,
        'labels': labels
    }


def create_dataloaders(image_paths: List[str], annotations: List[Dict],
                      batch_size: int = 2, num_workers: int = 4,
                      train_split: float = 0.8):
    """
    Create train and validation dataloaders.
    
    Args:
        image_paths: List of image paths
        annotations: List of annotations
        batch_size: Batch size
        num_workers: Number of workers
        train_split: Train/val split ratio
        
    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader
    
    # Split data
    n_train = int(len(image_paths) * train_split)
    train_images = image_paths[:n_train]
    train_annots = annotations[:n_train]
    val_images = image_paths[n_train:]
    val_annots = annotations[n_train:]
    
    # Create datasets
    train_dataset = TextDetectionDataset(train_images, train_annots)
    val_dataset = TextDetectionDataset(val_images, val_annots)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader

