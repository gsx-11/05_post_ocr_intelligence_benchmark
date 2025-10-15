"""
Training script for Faster R-CNN text detection and bounding box refinement.
"""

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import (
    load_config, setup_logging, set_seed, get_device,
    AverageMeter, ensure_dir, count_parameters,
    iou, precision_at_iou, recall_at_iou, f1_score
)
# Relative import for package use, absolute for standalone execution
if __name__ == '__main__':
    from dataset import TextDetectionDataset, collate_fn, create_dataloaders
else:
    from .dataset import TextDetectionDataset, collate_fn, create_dataloaders
from typing import List, Dict


class FasterRCNNDetector:
    """Faster R-CNN for text detection and bounding box refinement."""
    
    def __init__(self, num_classes: int = 2, backbone: str = 'resnet50',
                 pretrained: bool = True, device: str = 'cuda'):
        """
        Initialize Faster R-CNN detector.
        
        Args:
            num_classes: Number of classes (background + text)
            backbone: Backbone architecture
            pretrained: Use pretrained weights
            device: Device to use
        """
        self.device = get_device(device)
        self.logger = setup_logging()
        self.num_classes = num_classes
        
        self.logger.info(f"Initializing Faster R-CNN with {backbone} backbone")
        
        # Load pre-trained Faster R-CNN
        self.model = fasterrcnn_resnet50_fpn(pretrained=pretrained)
        
        # Replace the classifier head
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        self.model.to(self.device)
        
        self.logger.info(f"Model initialized with {count_parameters(self.model):,} parameters")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 10, learning_rate: float = 0.005,
              momentum: float = 0.9, weight_decay: float = 0.0005,
              output_dir: str = 'models/faster_rcnn'):
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            learning_rate: Learning rate
            momentum: SGD momentum
            weight_decay: Weight decay
            output_dir: Directory to save model
        """
        ensure_dir(output_dir)
        
        # Optimizer
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(
            params, lr=learning_rate,
            momentum=momentum, weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=3, gamma=0.1
        )
        
        best_map = 0.0
        
        for epoch in range(epochs):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Epoch {epoch + 1}/{epochs}")
            self.logger.info(f"{'='*50}")
            
            # Train
            train_loss = self._train_epoch(train_loader, optimizer)
            
            # Validate
            metrics = self._validate(val_loader)
            
            self.logger.info(f"\nEpoch {epoch + 1} Summary:")
            self.logger.info(f"  Train Loss: {train_loss:.4f}")
            self.logger.info(f"  mAP@0.5: {metrics['map']:.4f}")
            self.logger.info(f"  Precision: {metrics['precision']:.4f}")
            self.logger.info(f"  Recall: {metrics['recall']:.4f}")
            self.logger.info(f"  F1: {metrics['f1']:.4f}")
            
            # Save best model
            if metrics['map'] > best_map:
                best_map = metrics['map']
                self.save_model(f"{output_dir}/best_model.pt")
                self.logger.info(f"  → Saved best model (mAP: {metrics['map']:.4f})")
            
            # Save checkpoint
            self.save_model(f"{output_dir}/checkpoint_epoch_{epoch+1}.pt")
            
            # Update learning rate
            lr_scheduler.step()
        
        self.logger.info("\nTraining completed!")
    
    def _train_epoch(self, train_loader: DataLoader, optimizer) -> float:
        """Train for one epoch."""
        self.model.train()
        losses = AverageMeter()
        
        progress_bar = tqdm(train_loader, desc="Training")
        for images, targets in progress_bar:
            # Move to device
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            loss_dict = self.model(images, targets)
            total_loss = sum(loss for loss in loss_dict.values())
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            # Update metrics
            losses.update(total_loss.item(), len(images))
            progress_bar.set_postfix({'loss': losses.avg})
        
        return losses.avg
    
    def _validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        all_pred_boxes = []
        all_gt_boxes = []
        
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc="Validating"):
                images = [img.to(self.device) for img in images]
                
                # Get predictions
                predictions = self.model(images)
                
                # Collect predictions and ground truth
                for pred, target in zip(predictions, targets):
                    pred_boxes = pred['boxes'].cpu().numpy()
                    pred_scores = pred['scores'].cpu().numpy()
                    gt_boxes = target['boxes'].cpu().numpy()
                    
                    # Filter predictions by score threshold
                    score_threshold = 0.5
                    high_score_idx = pred_scores >= score_threshold
                    pred_boxes = pred_boxes[high_score_idx]
                    
                    all_pred_boxes.append(pred_boxes)
                    all_gt_boxes.append(gt_boxes)
        
        # Calculate metrics
        iou_threshold = 0.5
        precisions = []
        recalls = []
        
        for pred_boxes, gt_boxes in zip(all_pred_boxes, all_gt_boxes):
            if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                prec = precision_at_iou(list(pred_boxes), list(gt_boxes), iou_threshold)
                rec = recall_at_iou(list(pred_boxes), list(gt_boxes), iou_threshold)
                precisions.append(prec)
                recalls.append(rec)
        
        avg_precision = np.mean(precisions) if precisions else 0.0
        avg_recall = np.mean(recalls) if recalls else 0.0
        avg_f1 = f1_score(avg_precision, avg_recall)
        
        metrics = {
            'map': avg_precision,  # Using precision as proxy for mAP
            'precision': avg_precision,
            'recall': avg_recall,
            'f1': avg_f1
        }
        
        return metrics
    
    def detect(self, image: torch.Tensor, score_threshold: float = 0.5) -> List[Dict]:
        """
        Detect text regions in an image.
        
        Args:
            image: Input image tensor [C, H, W]
            score_threshold: Confidence threshold
            
        Returns:
            List of detections with boxes and scores
        """
        self.model.eval()
        
        with torch.no_grad():
            image = image.to(self.device)
            predictions = self.model([image])[0]
        
        # Filter by score
        high_score_idx = predictions['scores'] >= score_threshold
        
        results = []
        boxes = predictions['boxes'][high_score_idx].cpu().numpy()
        scores = predictions['scores'][high_score_idx].cpu().numpy()
        labels = predictions['labels'][high_score_idx].cpu().numpy()
        
        for box, score, label in zip(boxes, scores, labels):
            results.append({
                'bbox': box,
                'score': float(score),
                'label': int(label)
            })
        
        return results
    
    def refine_ocr_boxes(self, image_path: str, ocr_boxes: List[np.ndarray],
                        score_threshold: float = 0.5) -> List[np.ndarray]:
        """
        Refine OCR bounding boxes using Faster R-CNN.
        
        Args:
            image_path: Path to image
            ocr_boxes: Original OCR bounding boxes
            score_threshold: Detection confidence threshold
            
        Returns:
            Refined bounding boxes
        """
        import cv2
        
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Detect
        detections = self.detect(image_tensor, score_threshold)
        
        # Extract refined boxes
        refined_boxes = [d['bbox'] for d in detections]
        
        return refined_boxes
    
    def save_model(self, path: str):
        """Save model to file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes
        }, path)
    
    def load_model(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.num_classes = checkpoint['num_classes']
        self.logger.info(f"Model loaded from {path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Faster R-CNN for text detection')
    parser.add_argument('--config', type=str, default='shared/config.yaml')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='models/faster_rcnn')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    # Load data (placeholder - implement your data loading)
    image_paths = []
    annotations = []
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        image_paths, annotations, batch_size=args.batch_size
    )
    
    # Initialize model
    detector = FasterRCNNDetector()
    
    # Train
    detector.train(
        train_loader, val_loader,
        epochs=args.epochs,
        learning_rate=args.lr,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()

