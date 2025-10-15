"""Shared utilities for OCR intelligence benchmark."""

from .metrics import (
    levenshtein,
    char_error_rate,
    word_error_rate,
    bleu_score,
    iou,
    precision_at_iou,
    recall_at_iou,
    f1_score,
    mean_average_precision
)

from .utils import (
    setup_logging,
    load_config,
    save_config,
    set_seed,
    get_device,
    save_json,
    load_json,
    ensure_dir,
    count_parameters,
    format_time,
    normalize_text,
    split_dataset,
    AverageMeter,
    get_ocr_confusion_pairs,
    apply_ocr_noise
)

from .visualization import (
    plot_metrics_comparison,
    plot_confusion_matrix,
    visualize_bounding_boxes,
    visualize_bbox_comparison,
    plot_training_curves,
    plot_error_distribution,
    create_results_table,
    visualize_text_diff
)

__all__ = [
    # Metrics
    'levenshtein',
    'char_error_rate',
    'word_error_rate',
    'bleu_score',
    'iou',
    'precision_at_iou',
    'recall_at_iou',
    'f1_score',
    'mean_average_precision',
    # Utils
    'setup_logging',
    'load_config',
    'save_config',
    'set_seed',
    'get_device',
    'save_json',
    'load_json',
    'ensure_dir',
    'count_parameters',
    'format_time',
    'normalize_text',
    'split_dataset',
    'AverageMeter',
    'get_ocr_confusion_pairs',
    'apply_ocr_noise',
    # Visualization
    'plot_metrics_comparison',
    'plot_confusion_matrix',
    'visualize_bounding_boxes',
    'visualize_bbox_comparison',
    'plot_training_curves',
    'plot_error_distribution',
    'create_results_table',
    'visualize_text_diff'
]

