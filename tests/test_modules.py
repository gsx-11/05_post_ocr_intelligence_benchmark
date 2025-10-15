"""
Tests for module imports and basic functionality.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))


def test_import_ocr_reader():
    """Test OCR reader import."""
    try:
        from modules.ocr_reader import OCRReader
        print("✅ OCR Reader module imported successfully")
        return True
    except Exception as e:
        print(f"❌ OCR Reader import failed: {e}")
        return False


def test_import_bert():
    """Test BERT module import."""
    try:
        from modules.text_correction_bert import BERTCorrector
        print("✅ BERT Corrector module imported successfully")
        return True
    except Exception as e:
        print(f"❌ BERT Corrector import failed: {e}")
        return False


def test_import_cobert():
    """Test COBERT module import."""
    try:
        from modules.text_correction_cobert import COBERTCorrector, COBERT
        print("✅ COBERT Corrector module imported successfully")
        return True
    except Exception as e:
        print(f"❌ COBERT Corrector import failed: {e}")
        return False


def test_import_faster_rcnn():
    """Test Faster R-CNN module import."""
    try:
        from modules.layout_refinement_fasterrcnn import FasterRCNNDetector
        print("✅ Faster R-CNN Detector module imported successfully")
        return True
    except Exception as e:
        print(f"❌ Faster R-CNN Detector import failed: {e}")
        return False


def test_import_evaluation():
    """Test evaluation module import."""
    try:
        from modules.evaluation import OCRBenchmark
        print("✅ Evaluation module imported successfully")
        return True
    except Exception as e:
        print(f"❌ Evaluation module import failed: {e}")
        return False


def test_bert_initialization():
    """Test BERT model initialization."""
    try:
        from modules.text_correction_bert import BERTCorrector
        corrector = BERTCorrector(device='cpu')
        print("✅ BERT Corrector initialized successfully")
        return True
    except Exception as e:
        print(f"❌ BERT Corrector initialization failed: {e}")
        return False


def test_cobert_initialization():
    """Test COBERT model initialization."""
    try:
        from modules.text_correction_cobert import COBERTCorrector
        corrector = COBERTCorrector(device='cpu')
        print("✅ COBERT Corrector initialized successfully")
        return True
    except Exception as e:
        print(f"❌ COBERT Corrector initialization failed: {e}")
        return False


def test_faster_rcnn_initialization():
    """Test Faster R-CNN initialization."""
    try:
        from modules.layout_refinement_fasterrcnn import FasterRCNNDetector
        detector = FasterRCNNDetector(device='cpu')
        print("✅ Faster R-CNN Detector initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Faster R-CNN Detector initialization failed: {e}")
        return False


def test_benchmark_initialization():
    """Test benchmark initialization."""
    try:
        from modules.evaluation import OCRBenchmark
        benchmark = OCRBenchmark()
        print("✅ OCRBenchmark initialized successfully")
        return True
    except Exception as e:
        print(f"❌ OCRBenchmark initialization failed: {e}")
        return False


def test_benchmark_evaluation():
    """Test benchmark evaluation."""
    try:
        from modules.evaluation import OCRBenchmark
        benchmark = OCRBenchmark()
        
        predictions = ["The quick brown fox", "Hello world"]
        references = ["The quick brown fox", "Hello world"]
        
        metrics = benchmark.evaluate_text_correction(predictions, references, "Test")
        
        assert 'cer' in metrics
        assert 'wer' in metrics
        assert 'bleu' in metrics
        
        print(f"✅ Benchmark evaluation passed (CER: {metrics['cer']:.4f})")
        return True
    except Exception as e:
        print(f"❌ Benchmark evaluation failed: {e}")
        return False


if __name__ == '__main__':
    print("\n" + "="*60)
    print("RUNNING MODULE TESTS")
    print("="*60 + "\n")
    
    results = []
    
    # Import tests
    results.append(test_import_ocr_reader())
    results.append(test_import_bert())
    results.append(test_import_cobert())
    results.append(test_import_faster_rcnn())
    results.append(test_import_evaluation())
    
    print("\n" + "-"*60)
    print("INITIALIZATION TESTS")
    print("-"*60 + "\n")
    
    # Initialization tests (these may take longer)
    results.append(test_bert_initialization())
    results.append(test_cobert_initialization())
    results.append(test_faster_rcnn_initialization())
    results.append(test_benchmark_initialization())
    
    print("\n" + "-"*60)
    print("FUNCTIONALITY TESTS")
    print("-"*60 + "\n")
    
    results.append(test_benchmark_evaluation())
    
    print("\n" + "="*60)
    passed = sum(results)
    total = len(results)
    print(f"RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("✅ ALL MODULE TESTS PASSED!")
    else:
        print(f"⚠️  {total - passed} test(s) failed")
    print("="*60 + "\n")

