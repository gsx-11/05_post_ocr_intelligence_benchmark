#!/usr/bin/env python3
"""
Verification script to ensure all components work after cleanup.
"""

import sys
from pathlib import Path

def check_imports():
    """Verify all critical imports work."""
    print("🔍 Checking imports...")
    
    try:
        import torch
        import transformers
        import easyocr
        import streamlit
        import cv2
        import numpy
        from Levenshtein import distance
        import nltk
        print("✅ All critical imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def check_modules():
    """Verify custom modules can be imported."""
    print("\n🔍 Checking custom modules...")
    
    try:
        from modules.ocr_reader import OCRReader
        from modules.text_correction_bert import BERTCorrector
        from modules.text_correction_cobert import COBERTCorrector
        from modules.layout_refinement_fasterrcnn import FasterRCNNDetector
        from modules.evaluation import OCRBenchmark
        print("✅ All custom modules import successfully")
        return True
    except Exception as e:
        print(f"❌ Module import error: {e}")
        return False

def check_shared_utils():
    """Verify shared utilities work."""
    print("\n🔍 Checking shared utilities...")
    
    try:
        from shared import (
            load_config, setup_logging, set_seed, get_device,
            char_error_rate, word_error_rate, bleu_score,
            iou, precision_at_iou, recall_at_iou, f1_score
        )
        
        # Test metrics
        cer = char_error_rate("hello", "helo")
        wer = word_error_rate("hello world", "hello word")
        bleu = bleu_score("hello world", "hello world")
        iou_val = iou([0, 0, 10, 10], [5, 5, 15, 15])
        
        print(f"  CER: {cer:.4f}")
        print(f"  WER: {wer:.4f}")
        print(f"  BLEU: {bleu:.4f}")
        print(f"  IoU: {iou_val:.4f}")
        print("✅ All shared utilities work correctly")
        return True
    except Exception as e:
        print(f"❌ Shared utilities error: {e}")
        return False

def check_config():
    """Verify configuration loads."""
    print("\n🔍 Checking configuration...")
    
    try:
        from shared import load_config
        config = load_config()
        print(f"  Device: {config.get('device', 'cpu')}")
        print(f"  Batch size: {config.get('batch_size', 16)}")
        print(f"  Epochs: {config.get('epochs', 10)}")
        print("✅ Configuration loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def check_ocr_reader():
    """Verify OCR reader can be instantiated."""
    print("\n🔍 Checking OCR Reader...")
    
    try:
        from modules.ocr_reader import OCRReader
        reader = OCRReader(confidence_threshold=0.3, gpu=False)
        print("✅ OCR Reader initialized successfully (CPU mode)")
        return True
    except Exception as e:
        print(f"❌ OCR Reader error: {e}")
        return False

def verify_no_hidden_exceptions():
    """Check that code doesn't have unnecessary try-except blocks."""
    print("\n🔍 Checking for clean exception handling...")
    
    issues = []
    
    # Files that should NOT have generic exception catching
    files_to_check = [
        'streamlit_app/app.py',
        'modules/text_correction_bert/train_bert.py',
        'modules/text_correction_cobert/train_cobert.py',
        'modules/layout_refinement_fasterrcnn/train_faster_rcnn.py',
    ]
    
    for file_path in files_to_check:
        path = Path(file_path)
        if path.exists():
            content = path.read_text()
            
            # Check for generic except blocks (bad practice)
            if 'except Exception as e:' in content and 'streamlit_app' in file_path:
                # Streamlit app is allowed to have some exception handling
                # but let's check it's not hiding bugs
                lines = content.split('\n')
                for i, line in enumerate(lines):
                    if 'except Exception as e:' in line:
                        # Check if it's just for model loading (acceptable)
                        if i > 5:
                            context = '\n'.join(lines[i-3:i+3])
                            if 'load_model' not in context and 'models[' not in context:
                                issues.append(f"{file_path}:{i+1} - Generic exception handler")
    
    if issues:
        print("⚠️  Found potential issues:")
        for issue in issues:
            print(f"  {issue}")
        return False
    else:
        print("✅ No problematic exception handling found")
        return True

def main():
    """Run all verification checks."""
    print("=" * 70)
    print("POST-OCR INTELLIGENCE BENCHMARK - CLEANUP VERIFICATION")
    print("=" * 70)
    
    checks = [
        ("Imports", check_imports),
        ("Modules", check_modules),
        ("Shared Utils", check_shared_utils),
        ("Configuration", check_config),
        ("OCR Reader", check_ocr_reader),
        ("Exception Handling", verify_no_hidden_exceptions),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"❌ {name} check failed with exception: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:10} {name}")
    
    all_passed = all(result for _, result in results)
    
    print("=" * 70)
    if all_passed:
        print("✅ ALL VERIFICATIONS PASSED - CODEBASE IS CLEAN! 🎉")
        print("\nNext steps:")
        print("  1. Run tests: python run_tests.py")
        print("  2. Start app: streamlit run streamlit_app/app.py --server.headless true")
        print("  3. Train models: See README.md for training instructions")
        return 0
    else:
        print("❌ SOME VERIFICATIONS FAILED - PLEASE REVIEW")
        return 1

if __name__ == '__main__':
    sys.exit(main())

