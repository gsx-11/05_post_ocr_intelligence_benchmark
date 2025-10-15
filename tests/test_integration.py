"""
Integration tests for the complete pipeline.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np


def test_text_correction_pipeline():
    """Test text correction pipeline."""
    try:
        from modules.text_correction_bert import BERTCorrector
        from modules.evaluation import OCRBenchmark
        from shared import char_error_rate
        
        # Initialize
        corrector = BERTCorrector(device='cpu')
        benchmark = OCRBenchmark()
        
        # Sample data
        noisy_text = "Th3 qu1ck br0wn f0x"
        reference = "The quick brown fox"
        
        # Note: Without trained weights, we can't actually correct
        # But we can test the evaluation
        metrics = benchmark.evaluate_text_correction(
            [noisy_text], [reference], "Test_Pipeline"
        )
        
        print(f"✅ Text correction pipeline test passed")
        print(f"   CER: {metrics['cer']:.4f}")
        print(f"   WER: {metrics['wer']:.4f}")
        return True
    except Exception as e:
        print(f"❌ Text correction pipeline failed: {e}")
        return False


def test_layout_refinement_pipeline():
    """Test layout refinement pipeline."""
    try:
        from modules.layout_refinement_fasterrcnn import FasterRCNNDetector
        from modules.evaluation import OCRBenchmark
        
        # Initialize
        detector = FasterRCNNDetector(device='cpu')
        benchmark = OCRBenchmark()
        
        # Sample data
        pred_boxes = [[np.array([10, 10, 100, 100])]]
        gt_boxes = [[np.array([12, 12, 98, 98])]]
        
        metrics = benchmark.evaluate_layout_refinement(
            pred_boxes, gt_boxes, "Test_Layout"
        )
        
        print(f"✅ Layout refinement pipeline test passed")
        print(f"   IoU: {metrics['iou']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        return True
    except Exception as e:
        print(f"❌ Layout refinement pipeline failed: {e}")
        return False


def test_end_to_end_evaluation():
    """Test end-to-end evaluation."""
    try:
        from modules.evaluation import OCRBenchmark, compare_text_models
        
        # Sample data
        ocr_texts = ["Th3 quick br0wn fox", "Hell0 w0rld"]
        bert_texts = ["The quick brown fox", "Hello world"]
        cobert_texts = ["The quick brown fox", "Hello world"]
        ground_truth = ["The quick brown fox", "Hello world"]
        
        # Compare models
        df = compare_text_models(ocr_texts, bert_texts, cobert_texts, ground_truth)
        
        assert len(df) == 3  # Raw_OCR, BERT, COBERT
        assert 'cer' in df.columns
        assert 'wer' in df.columns
        
        print(f"✅ End-to-end evaluation test passed")
        print("\nComparison Results:")
        print(df[['cer', 'wer', 'bleu']].to_string())
        return True
    except Exception as e:
        print(f"❌ End-to-end evaluation failed: {e}")
        return False


if __name__ == '__main__':
    print("\n" + "="*60)
    print("RUNNING INTEGRATION TESTS")
    print("="*60 + "\n")
    
    results = []
    
    results.append(test_text_correction_pipeline())
    print()
    results.append(test_layout_refinement_pipeline())
    print()
    results.append(test_end_to_end_evaluation())
    
    print("\n" + "="*60)
    passed = sum(results)
    total = len(results)
    print(f"RESULTS: {passed}/{total} integration tests passed")
    
    if passed == total:
        print("✅ ALL INTEGRATION TESTS PASSED!")
    else:
        print(f"⚠️  {total - passed} test(s) failed")
    print("="*60 + "\n")

