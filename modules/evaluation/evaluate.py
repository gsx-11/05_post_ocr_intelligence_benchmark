"""
Unified evaluation module for OCR correction and layout refinement.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import (
    char_error_rate, word_error_rate, bleu_score, levenshtein,
    iou, precision_at_iou, recall_at_iou, f1_score,
    plot_metrics_comparison, create_results_table, visualize_bbox_comparison
)
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import json


class OCRBenchmark:
    """Benchmark for OCR correction and layout refinement."""
    
    def __init__(self):
        """Initialize benchmark."""
        self.results = {}
    
    def evaluate_text_correction(self, predictions: List[str], 
                                 references: List[str],
                                 model_name: str = "model") -> Dict[str, float]:
        """
        Evaluate text correction performance.
        
        Args:
            predictions: List of predicted texts
            references: List of reference (ground truth) texts
            model_name: Name of the model
            
        Returns:
            Dictionary of metrics
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have same length")
        
        # Calculate metrics
        cer_scores = [char_error_rate(p, r) for p, r in zip(predictions, references)]
        wer_scores = [word_error_rate(p, r) for p, r in zip(predictions, references)]
        bleu_scores = [bleu_score(p, r) for p, r in zip(predictions, references)]
        lev_distances = [levenshtein(p, r) for p, r in zip(predictions, references)]
        
        metrics = {
            'cer': np.mean(cer_scores),
            'cer_std': np.std(cer_scores),
            'wer': np.mean(wer_scores),
            'wer_std': np.std(wer_scores),
            'bleu': np.mean(bleu_scores),
            'bleu_std': np.std(bleu_scores),
            'levenshtein': np.mean(lev_distances),
            'levenshtein_std': np.std(lev_distances),
            'samples': len(predictions)
        }
        
        self.results[model_name] = metrics
        return metrics
    
    def evaluate_layout_refinement(self, predicted_boxes: List[List[np.ndarray]],
                                   ground_truth_boxes: List[List[np.ndarray]],
                                   model_name: str = "model",
                                   iou_threshold: float = 0.5) -> Dict[str, float]:
        """
        Evaluate layout refinement performance.
        
        Args:
            predicted_boxes: List of predicted bounding boxes per image
            ground_truth_boxes: List of ground truth bounding boxes per image
            model_name: Name of the model
            iou_threshold: IoU threshold for matching
            
        Returns:
            Dictionary of metrics
        """
        if len(predicted_boxes) != len(ground_truth_boxes):
            raise ValueError("Predictions and ground truth must have same length")
        
        # Calculate metrics per image
        iou_scores = []
        precisions = []
        recalls = []
        
        for pred_boxes, gt_boxes in zip(predicted_boxes, ground_truth_boxes):
            if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                # Calculate average IoU
                max_ious = []
                for pred_box in pred_boxes:
                    ious = [iou(pred_box, gt_box) for gt_box in gt_boxes]
                    max_ious.append(max(ious) if ious else 0)
                iou_scores.extend(max_ious)
                
                # Calculate precision and recall
                prec = precision_at_iou(pred_boxes, gt_boxes, iou_threshold)
                rec = recall_at_iou(pred_boxes, gt_boxes, iou_threshold)
                precisions.append(prec)
                recalls.append(rec)
        
        avg_precision = np.mean(precisions) if precisions else 0.0
        avg_recall = np.mean(recalls) if recalls else 0.0
        
        metrics = {
            'iou': np.mean(iou_scores) if iou_scores else 0.0,
            'iou_std': np.std(iou_scores) if iou_scores else 0.0,
            'precision': avg_precision,
            'recall': avg_recall,
            'f1': f1_score(avg_precision, avg_recall),
            'samples': len(predicted_boxes)
        }
        
        self.results[model_name] = metrics
        return metrics
    
    def evaluate_pipeline(self, ocr_outputs: List[str],
                         corrected_texts: Dict[str, List[str]],
                         refined_boxes: Dict[str, List[List[np.ndarray]]],
                         ground_truth_texts: List[str],
                         ground_truth_boxes: List[List[np.ndarray]]) -> pd.DataFrame:
        """
        Evaluate complete OCR → correction → refinement pipeline.
        
        Args:
            ocr_outputs: Raw OCR text outputs
            corrected_texts: Dictionary of {model_name: corrected_texts}
            refined_boxes: Dictionary of {model_name: refined_boxes}
            ground_truth_texts: Ground truth texts
            ground_truth_boxes: Ground truth bounding boxes
            
        Returns:
            DataFrame with comparative results
        """
        all_results = {}
        
        # Evaluate raw OCR
        ocr_metrics = self.evaluate_text_correction(
            ocr_outputs, ground_truth_texts, "OCR_Raw"
        )
        all_results["OCR_Raw"] = ocr_metrics
        
        # Evaluate corrected texts
        for model_name, texts in corrected_texts.items():
            metrics = self.evaluate_text_correction(
                texts, ground_truth_texts, model_name
            )
            all_results[model_name] = metrics
        
        # Evaluate refined boxes
        for model_name, boxes in refined_boxes.items():
            metrics = self.evaluate_layout_refinement(
                boxes, ground_truth_boxes, f"{model_name}_bbox"
            )
            all_results[f"{model_name}_bbox"] = metrics
        
        # Create results table
        df = pd.DataFrame(all_results).T
        return df
    
    def compare_models(self, save_path: str = None) -> pd.DataFrame:
        """
        Compare all evaluated models.
        
        Args:
            save_path: Optional path to save comparison table
            
        Returns:
            Comparison DataFrame
        """
        df = pd.DataFrame(self.results).T
        
        if save_path:
            df.to_csv(save_path)
        
        return df
    
    def plot_results(self, save_path: str = None):
        """
        Plot comparison results.
        
        Args:
            save_path: Optional path to save plot
        """
        plot_metrics_comparison(self.results, save_path)
    
    def save_results(self, filepath: str):
        """
        Save results to JSON file.
        
        Args:
            filepath: Path to output JSON file
        """
        # Convert numpy values to Python types
        json_results = {}
        for model, metrics in self.results.items():
            json_results[model] = {
                k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in metrics.items()
            }
        
        with open(filepath, 'w') as f:
            json.dump(json_results, f, indent=2)
    
    def load_results(self, filepath: str):
        """
        Load results from JSON file.
        
        Args:
            filepath: Path to input JSON file
        """
        with open(filepath, 'r') as f:
            self.results = json.load(f)
    
    def generate_report(self, output_path: str = "evaluation_report.txt"):
        """
        Generate a detailed evaluation report.
        
        Args:
            output_path: Path to save report
        """
        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("OCR INTELLIGENCE BENCHMARK REPORT\n")
            f.write("="*60 + "\n\n")
            
            for model_name, metrics in self.results.items():
                f.write(f"\n{model_name}\n")
                f.write("-" * 40 + "\n")
                
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        f.write(f"  {metric:20s}: {value:.4f}\n")
                    else:
                        f.write(f"  {metric:20s}: {value}\n")
            
            f.write("\n" + "="*60 + "\n")
        
        print(f"Report saved to {output_path}")


def compare_text_models(ocr_texts: List[str],
                       bert_texts: List[str],
                       cobert_texts: List[str],
                       ground_truth: List[str]) -> pd.DataFrame:
    """
    Quick comparison of text correction models.
    
    Args:
        ocr_texts: Raw OCR outputs
        bert_texts: BERT-corrected texts
        cobert_texts: COBERT-corrected texts
        ground_truth: Ground truth texts
        
    Returns:
        Comparison DataFrame
    """
    benchmark = OCRBenchmark()
    
    benchmark.evaluate_text_correction(ocr_texts, ground_truth, "Raw_OCR")
    benchmark.evaluate_text_correction(bert_texts, ground_truth, "BERT")
    benchmark.evaluate_text_correction(cobert_texts, ground_truth, "COBERT")
    
    return benchmark.compare_models()


def compare_bbox_models(ocr_boxes: List[List[np.ndarray]],
                       refined_boxes: List[List[np.ndarray]],
                       ground_truth: List[List[np.ndarray]]) -> pd.DataFrame:
    """
    Quick comparison of bounding box refinement.
    
    Args:
        ocr_boxes: Raw OCR bounding boxes
        refined_boxes: Faster R-CNN refined boxes
        ground_truth: Ground truth boxes
        
    Returns:
        Comparison DataFrame
    """
    benchmark = OCRBenchmark()
    
    benchmark.evaluate_layout_refinement(ocr_boxes, ground_truth, "Raw_OCR")
    benchmark.evaluate_layout_refinement(refined_boxes, ground_truth, "Faster_RCNN")
    
    return benchmark.compare_models()


if __name__ == '__main__':
    # Example usage
    benchmark = OCRBenchmark()
    
    # Example data
    predictions = ["The quick brown fox", "Hello world"]
    references = ["The quick brown fox", "Hello world"]
    
    metrics = benchmark.evaluate_text_correction(predictions, references, "Example_Model")
    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    
    # Generate report
    benchmark.generate_report()

