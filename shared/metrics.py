"""
Shared metrics for evaluating OCR correction and layout refinement.
"""

import numpy as np
from typing import List, Tuple, Union
from Levenshtein import distance as levenshtein_distance
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


def levenshtein(a: str, b: str) -> int:
    """
    Calculate Levenshtein distance between two strings.
    
    Args:
        a: First string
        b: Second string
        
    Returns:
        Levenshtein distance (minimum edit operations)
    """
    return levenshtein_distance(a, b)


def char_error_rate(prediction: str, reference: str) -> float:
    """
    Calculate Character Error Rate (CER).
    
    CER = (S + D + I) / N
    where S=substitutions, D=deletions, I=insertions, N=length of reference
    
    Args:
        prediction: Predicted text
        reference: Ground truth text
        
    Returns:
        Character error rate (0.0 to 1.0+)
    """
    if len(reference) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    
    distance = levenshtein(prediction, reference)
    return distance / len(reference)


def word_error_rate(prediction: str, reference: str) -> float:
    """
    Calculate Word Error Rate (WER).
    
    WER = (S + D + I) / N
    where S=substitutions, D=deletions, I=insertions, N=number of words in reference
    
    Args:
        prediction: Predicted text
        reference: Ground truth text
        
    Returns:
        Word error rate (0.0 to 1.0+)
    """
    pred_words = prediction.split()
    ref_words = reference.split()
    
    if len(ref_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    
    # Use Levenshtein distance on word sequences
    distance = levenshtein_distance(pred_words, ref_words)
    return distance / len(ref_words)


def bleu_score(prediction: str, reference: str, n: int = 4) -> float:
    """
    Calculate BLEU score for text comparison.
    
    Args:
        prediction: Predicted text
        reference: Ground truth text
        n: Maximum n-gram order (default: 4)
        
    Returns:
        BLEU score (0.0 to 1.0)
    """
    pred_tokens = prediction.split()
    ref_tokens = reference.split()
    
    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    # Use smoothing to avoid zero scores
    smoothing = SmoothingFunction()
    weights = tuple([1.0 / n] * n)
    
    return sentence_bleu(
        [ref_tokens], 
        pred_tokens, 
        weights=weights,
        smoothing_function=smoothing.method1
    )


def iou(boxA: Union[List[float], np.ndarray], 
        boxB: Union[List[float], np.ndarray]) -> float:
    """
    Calculate Intersection over Union (IoU) for bounding boxes.
    
    Args:
        boxA: First bounding box [x1, y1, x2, y2] or [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        boxB: Second bounding box in same format
        
    Returns:
        IoU score (0.0 to 1.0)
    """
    # Convert to numpy arrays
    boxA = np.array(boxA)
    boxB = np.array(boxB)
    
    # Handle different box formats
    if boxA.shape == (4, 2):  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        x1A, y1A = boxA.min(axis=0)
        x2A, y2A = boxA.max(axis=0)
    else:  # [x1, y1, x2, y2]
        x1A, y1A, x2A, y2A = boxA
        
    if boxB.shape == (4, 2):
        x1B, y1B = boxB.min(axis=0)
        x2B, y2B = boxB.max(axis=0)
    else:
        x1B, y1B, x2B, y2B = boxB
    
    # Calculate intersection area
    xA = max(x1A, x1B)
    yA = max(y1A, y1B)
    xB = min(x2A, x2B)
    yB = min(y2A, y2B)
    
    intersection = max(0, xB - xA) * max(0, yB - yA)
    
    # Calculate union area
    boxA_area = (x2A - x1A) * (y2A - y1A)
    boxB_area = (x2B - x1B) * (y2B - y1B)
    union = boxA_area + boxB_area - intersection
    
    # Calculate IoU
    if union == 0:
        return 0.0
    
    return intersection / union


def precision_at_iou(predictions: List[np.ndarray], 
                      ground_truths: List[np.ndarray], 
                      iou_threshold: float = 0.5) -> float:
    """
    Calculate precision at a given IoU threshold.
    
    Args:
        predictions: List of predicted bounding boxes
        ground_truths: List of ground truth bounding boxes
        iou_threshold: IoU threshold for considering a detection correct
        
    Returns:
        Precision score (0.0 to 1.0)
    """
    if len(predictions) == 0:
        return 0.0
    
    true_positives = 0
    matched_gts = set()
    
    for pred in predictions:
        for idx, gt in enumerate(ground_truths):
            if idx not in matched_gts:
                if iou(pred, gt) >= iou_threshold:
                    true_positives += 1
                    matched_gts.add(idx)
                    break
    
    return true_positives / len(predictions)


def recall_at_iou(predictions: List[np.ndarray], 
                   ground_truths: List[np.ndarray], 
                   iou_threshold: float = 0.5) -> float:
    """
    Calculate recall at a given IoU threshold.
    
    Args:
        predictions: List of predicted bounding boxes
        ground_truths: List of ground truth bounding boxes
        iou_threshold: IoU threshold for considering a detection correct
        
    Returns:
        Recall score (0.0 to 1.0)
    """
    if len(ground_truths) == 0:
        return 0.0
    
    true_positives = 0
    matched_gts = set()
    
    for pred in predictions:
        for idx, gt in enumerate(ground_truths):
            if idx not in matched_gts:
                if iou(pred, gt) >= iou_threshold:
                    true_positives += 1
                    matched_gts.add(idx)
                    break
    
    return true_positives / len(ground_truths)


def f1_score(precision: float, recall: float) -> float:
    """
    Calculate F1 score from precision and recall.
    
    Args:
        precision: Precision value
        recall: Recall value
        
    Returns:
        F1 score (harmonic mean of precision and recall)
    """
    if precision + recall == 0:
        return 0.0
    
    return 2 * (precision * recall) / (precision + recall)


def mean_average_precision(predictions: List[List[np.ndarray]], 
                             ground_truths: List[List[np.ndarray]], 
                             iou_thresholds: List[float] = None) -> float:
    """
    Calculate mean Average Precision (mAP) across multiple IoU thresholds.
    
    Args:
        predictions: List of prediction lists (one per image)
        ground_truths: List of ground truth lists (one per image)
        iou_thresholds: List of IoU thresholds (default: [0.5, 0.55, ..., 0.95])
        
    Returns:
        Mean average precision
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5 + 0.05 * i for i in range(10)]
    
    aps = []
    for threshold in iou_thresholds:
        precisions = []
        for preds, gts in zip(predictions, ground_truths):
            prec = precision_at_iou(preds, gts, threshold)
            precisions.append(prec)
        aps.append(np.mean(precisions))
    
    return np.mean(aps)

