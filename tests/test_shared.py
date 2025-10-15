"""
Tests for shared utilities.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from shared.metrics import (
    levenshtein, char_error_rate, word_error_rate, 
    bleu_score, iou, precision_at_iou, recall_at_iou
)
from shared.utils import (
    set_seed, get_device, normalize_text, 
    get_ocr_confusion_pairs, apply_ocr_noise
)


def test_levenshtein():
    """Test Levenshtein distance."""
    assert levenshtein("hello", "hello") == 0
    assert levenshtein("hello", "hallo") == 1
    assert levenshtein("", "") == 0
    print("✅ Levenshtein test passed")


def test_char_error_rate():
    """Test CER calculation."""
    assert char_error_rate("hello", "hello") == 0.0
    assert char_error_rate("hello", "hallo") > 0
    assert char_error_rate("", "") == 0.0
    print("✅ CER test passed")


def test_word_error_rate():
    """Test WER calculation."""
    assert word_error_rate("hello world", "hello world") == 0.0
    assert word_error_rate("hello world", "hello earth") > 0
    print("✅ WER test passed")


def test_bleu_score():
    """Test BLEU score."""
    score = bleu_score("the quick brown fox", "the quick brown fox")
    assert score > 0.9
    print(f"✅ BLEU test passed (score: {score:.4f})")


def test_iou():
    """Test IoU calculation."""
    box1 = [10, 10, 100, 100]
    box2 = [10, 10, 100, 100]
    assert iou(box1, box2) == 1.0
    
    box3 = [50, 50, 150, 150]
    overlap = iou(box1, box3)
    assert 0 < overlap < 1
    print(f"✅ IoU test passed (overlap: {overlap:.4f})")


def test_precision_recall():
    """Test precision and recall at IoU."""
    pred_boxes = [np.array([10, 10, 100, 100])]
    gt_boxes = [np.array([12, 12, 98, 98])]
    
    prec = precision_at_iou(pred_boxes, gt_boxes, iou_threshold=0.5)
    rec = recall_at_iou(pred_boxes, gt_boxes, iou_threshold=0.5)
    
    assert 0 <= prec <= 1
    assert 0 <= rec <= 1
    print(f"✅ Precision/Recall test passed (P: {prec:.4f}, R: {rec:.4f})")


def test_normalize_text():
    """Test text normalization."""
    text = "  Hello   World  "
    normalized = normalize_text(text)
    assert normalized == "hello world"
    print("✅ Text normalization test passed")


def test_ocr_confusion_pairs():
    """Test OCR confusion pairs."""
    pairs = get_ocr_confusion_pairs()
    assert len(pairs) > 0
    assert ('O', '0') in pairs or ('0', 'O') in pairs
    print(f"✅ OCR confusion pairs test passed ({len(pairs)} pairs)")


def test_apply_ocr_noise():
    """Test OCR noise application."""
    text = "The quick brown fox jumps over the lazy dog"
    noisy = apply_ocr_noise(text, noise_prob=0.2)
    # Note: Length may change due to multi-char substitutions (e.g., m <-> rn)
    assert isinstance(noisy, str)
    assert len(noisy) > 0
    print(f"✅ OCR noise test passed")
    print(f"   Original: {text}")
    print(f"   Noisy:    {noisy}")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("RUNNING SHARED UTILITIES TESTS")
    print("="*60 + "\n")
    
    test_levenshtein()
    test_char_error_rate()
    test_word_error_rate()
    test_bleu_score()
    test_iou()
    test_precision_recall()
    test_normalize_text()
    test_ocr_confusion_pairs()
    test_apply_ocr_noise()
    
    print("\n" + "="*60)
    print("✅ ALL SHARED TESTS PASSED!")
    print("="*60 + "\n")

