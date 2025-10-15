"""
Visualization utilities for OCR intelligence benchmark.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
import cv2
from pathlib import Path


def plot_metrics_comparison(results: Dict[str, Dict[str, float]], 
                            save_path: str = None,
                            figsize: Tuple[int, int] = (12, 6)):
    """
    Plot comparison of metrics across different models.
    
    Args:
        results: Dictionary of {model_name: {metric: value}}
        save_path: Optional path to save figure
        figsize: Figure size
    """
    df = pd.DataFrame(results).T
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Text metrics (lower is better for CER/WER)
    text_metrics = [col for col in df.columns if col in ['cer', 'wer', 'levenshtein']]
    if text_metrics:
        df[text_metrics].plot(kind='bar', ax=axes[0], rot=45)
        axes[0].set_title('Text Correction Metrics (Lower is Better)')
        axes[0].set_ylabel('Error Rate')
        axes[0].legend(loc='upper right')
        axes[0].grid(True, alpha=0.3)
    
    # Quality metrics (higher is better for BLEU/IoU)
    quality_metrics = [col for col in df.columns if col in ['bleu', 'iou', 'precision', 'recall', 'f1']]
    if quality_metrics:
        df[quality_metrics].plot(kind='bar', ax=axes[1], rot=45)
        axes[1].set_title('Quality Metrics (Higher is Better)')
        axes[1].set_ylabel('Score')
        axes[1].legend(loc='lower right')
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_confusion_matrix(predictions: List[str], 
                          references: List[str],
                          save_path: str = None,
                          figsize: Tuple[int, int] = (10, 8)):
    """
    Plot character-level confusion matrix.
    
    Args:
        predictions: List of predicted texts
        references: List of reference texts
        save_path: Optional path to save figure
        figsize: Figure size
    """
    # Collect character pairs
    char_pairs = []
    for pred, ref in zip(predictions, references):
        for p, r in zip(pred, ref):
            char_pairs.append((r, p))
    
    # Get unique characters
    all_chars = sorted(set([c for pair in char_pairs for c in pair]))
    char_to_idx = {c: i for i, c in enumerate(all_chars)}
    
    # Build confusion matrix
    matrix = np.zeros((len(all_chars), len(all_chars)))
    for ref_char, pred_char in char_pairs:
        matrix[char_to_idx[ref_char], char_to_idx[pred_char]] += 1
    
    # Normalize by row
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, row_sums, where=row_sums != 0)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(matrix, xticklabels=all_chars, yticklabels=all_chars,
                cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Probability'})
    ax.set_title('Character Confusion Matrix')
    ax.set_xlabel('Predicted Character')
    ax.set_ylabel('True Character')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def visualize_bounding_boxes(image_path: str, 
                             boxes: List[np.ndarray],
                             labels: List[str] = None,
                             title: str = "Bounding Boxes",
                             save_path: str = None,
                             figsize: Tuple[int, int] = (12, 8)):
    """
    Visualize bounding boxes on an image.
    
    Args:
        image_path: Path to image
        boxes: List of bounding boxes
        labels: Optional list of labels for each box
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    """
    # Load image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    
    # Draw boxes
    for i, box in enumerate(boxes):
        box = np.array(box)
        
        # Handle different box formats
        if box.shape == (4, 2):  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            x1, y1 = box.min(axis=0)
            x2, y2 = box.max(axis=0)
        else:  # [x1, y1, x2, y2]
            x1, y1, x2, y2 = box
        
        width = x2 - x1
        height = y2 - y1
        
        # Create rectangle
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label if provided
        if labels and i < len(labels):
            ax.text(x1, y1 - 5, labels[i], 
                   bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                   fontsize=8, color='white')
    
    ax.set_title(title)
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def visualize_bbox_comparison(image_path: str,
                              ocr_boxes: List[np.ndarray],
                              refined_boxes: List[np.ndarray],
                              ground_truth: List[np.ndarray] = None,
                              save_path: str = None,
                              figsize: Tuple[int, int] = (18, 6)):
    """
    Compare bounding boxes: OCR vs Refined vs Ground Truth.
    
    Args:
        image_path: Path to image
        ocr_boxes: OCR-detected boxes
        refined_boxes: Refined boxes from Faster R-CNN
        ground_truth: Optional ground truth boxes
        save_path: Optional path to save figure
        figsize: Figure size
    """
    # Load image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    n_plots = 3 if ground_truth else 2
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    # Plot OCR boxes
    axes[0].imshow(image)
    for box in ocr_boxes:
        box = np.array(box)
        if box.shape == (4, 2):
            x1, y1 = box.min(axis=0)
            x2, y2 = box.max(axis=0)
        else:
            x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                 linewidth=2, edgecolor='blue', facecolor='none')
        axes[0].add_patch(rect)
    axes[0].set_title('OCR Boxes', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Plot refined boxes
    axes[1].imshow(image)
    for box in refined_boxes:
        box = np.array(box)
        if box.shape == (4, 2):
            x1, y1 = box.min(axis=0)
            x2, y2 = box.max(axis=0)
        else:
            x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                 linewidth=2, edgecolor='green', facecolor='none')
        axes[1].add_patch(rect)
    axes[1].set_title('Refined Boxes (Faster R-CNN)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Plot ground truth boxes if provided
    if ground_truth:
        axes[2].imshow(image)
        for box in ground_truth:
            box = np.array(box)
            if box.shape == (4, 2):
                x1, y1 = box.min(axis=0)
                x2, y2 = box.max(axis=0)
            else:
                x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                     linewidth=2, edgecolor='red', facecolor='none')
            axes[2].add_patch(rect)
        axes[2].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_training_curves(train_losses: List[float],
                         val_losses: List[float] = None,
                         metrics: Dict[str, List[float]] = None,
                         save_path: str = None,
                         figsize: Tuple[int, int] = (14, 5)):
    """
    Plot training and validation curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: Optional list of validation losses per epoch
        metrics: Optional dictionary of metric name to list of values
        save_path: Optional path to save figure
        figsize: Figure size
    """
    n_plots = 2 if metrics else 1
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    # Plot losses
    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    if val_losses:
        axes[0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Progress')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot metrics if provided
    if metrics:
        for metric_name, values in metrics.items():
            axes[1].plot(epochs[:len(values)], values, label=metric_name, linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Metric Value')
        axes[1].set_title('Evaluation Metrics')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_error_distribution(errors: List[float],
                           metric_name: str = "Error",
                           save_path: str = None,
                           figsize: Tuple[int, int] = (10, 6)):
    """
    Plot distribution of errors.
    
    Args:
        errors: List of error values
        metric_name: Name of the metric
        save_path: Optional path to save figure
        figsize: Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram
    ax1.hist(errors, bins=30, edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(errors), color='r', linestyle='--', 
                label=f'Mean: {np.mean(errors):.3f}')
    ax1.axvline(np.median(errors), color='g', linestyle='--',
                label=f'Median: {np.median(errors):.3f}')
    ax1.set_xlabel(metric_name)
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'{metric_name} Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    ax2.boxplot(errors, vert=True)
    ax2.set_ylabel(metric_name)
    ax2.set_title(f'{metric_name} Box Plot')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def create_results_table(results: Dict[str, Dict[str, Any]],
                        save_path: str = None) -> pd.DataFrame:
    """
    Create a formatted results table.
    
    Args:
        results: Dictionary of {model_name: {metric: value}}
        save_path: Optional path to save table as CSV
        
    Returns:
        Pandas DataFrame with results
    """
    df = pd.DataFrame(results).T
    
    # Format numeric columns
    for col in df.columns:
        if df[col].dtype in [np.float64, np.float32]:
            df[col] = df[col].apply(lambda x: f'{x:.4f}')
    
    if save_path:
        df.to_csv(save_path)
    
    return df


def visualize_text_diff(original: str, corrected: str, reference: str = None,
                       save_path: str = None, figsize: Tuple[int, int] = (12, 8)):
    """
    Visualize differences between original, corrected, and reference texts.
    
    Args:
        original: Original OCR text
        corrected: Corrected text
        reference: Optional reference/ground truth text
        save_path: Optional path to save figure
        figsize: Figure size
    """
    import difflib
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    
    texts = [f"Original:\n{original}", f"Corrected:\n{corrected}"]
    if reference:
        texts.append(f"Reference:\n{reference}")
    
    # Create text display
    y_pos = 0.9
    for text in texts:
        ax.text(0.05, y_pos, text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               fontfamily='monospace')
        y_pos -= 0.3
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

