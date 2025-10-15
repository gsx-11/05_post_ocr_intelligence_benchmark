"""
OCR Reader Module - Extract text and bounding boxes from images.
"""

import easyocr
import cv2
import numpy as np
from typing import List, Dict, Any, Union
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from shared import load_config, setup_logging


class OCRReader:
    """OCR Reader using EasyOCR for text extraction."""
    
    def __init__(self, languages: List[str] = None, gpu: bool = True,
                 confidence_threshold: float = 0.3, config_path: str = None):
        """
        Initialize OCR reader.
        
        Args:
            languages: List of language codes (default: ['en'])
            gpu: Use GPU if available
            confidence_threshold: Minimum confidence score for detections
            config_path: Path to config file
        """
        self.logger = setup_logging()
        
        # Load config if provided
        if config_path:
            config = load_config(config_path)
            ocr_config = config.get('ocr', {})
            languages = languages or ocr_config.get('languages', ['en'])
            gpu = ocr_config.get('gpu', True)
            confidence_threshold = ocr_config.get('confidence_threshold', 0.3)
        else:
            languages = languages or ['en']
        
        self.languages = languages
        self.gpu = gpu
        self.confidence_threshold = confidence_threshold
        
        self.logger.info(f"Initializing EasyOCR with languages: {languages}")
        self.reader = easyocr.Reader(languages, gpu=gpu)
        self.logger.info("EasyOCR initialized successfully")
    
    def extract_text(self, image_path: Union[str, Path], 
                     return_confidence: bool = True) -> List[Dict[str, Any]]:
        """
        Extract text and bounding boxes from an image.
        
        Args:
            image_path: Path to image file
            return_confidence: Include confidence scores
            
        Returns:
            List of dictionaries with 'text', 'bbox', and optionally 'conf'
        """
        image_path = str(image_path)
        self.logger.info(f"Processing image: {image_path}")
        
        # Read text with EasyOCR
        results = self.reader.readtext(image_path)
        
        # Format results
        formatted_results = []
        for bbox, text, confidence in results:
            if confidence >= self.confidence_threshold:
                result = {
                    'text': text,
                    'bbox': np.array(bbox)  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                }
                if return_confidence:
                    result['conf'] = confidence
                formatted_results.append(result)
        
        self.logger.info(f"Extracted {len(formatted_results)} text regions")
        return formatted_results
    
    def extract_text_batch(self, image_paths: List[Union[str, Path]],
                          return_confidence: bool = True) -> List[List[Dict[str, Any]]]:
        """
        Extract text from multiple images.
        
        Args:
            image_paths: List of image paths
            return_confidence: Include confidence scores
            
        Returns:
            List of results for each image
        """
        results = []
        for image_path in image_paths:
            result = self.extract_text(image_path, return_confidence)
            results.append(result)
        return results
    
    def visualize_detections(self, image_path: Union[str, Path],
                            save_path: Union[str, Path] = None) -> np.ndarray:
        """
        Visualize OCR detections on image.
        
        Args:
            image_path: Path to input image
            save_path: Optional path to save visualization
            
        Returns:
            Image with drawn bounding boxes
        """
        image_path = str(image_path)
        results = self.extract_text(image_path)
        
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Draw bounding boxes and text
        for result in results:
            bbox = result['bbox']
            text = result['text']
            conf = result.get('conf', 1.0)
            
            # Convert bbox to integer points
            pts = bbox.astype(np.int32).reshape((-1, 1, 2))
            
            # Draw polygon
            cv2.polylines(image, [pts], True, (0, 255, 0), 2)
            
            # Put text
            x, y = int(bbox[0][0]), int(bbox[0][1])
            label = f"{text} ({conf:.2f})"
            cv2.putText(image, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Save if path provided
        if save_path:
            output_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(save_path), output_image)
            self.logger.info(f"Saved visualization to {save_path}")
        
        return image
    
    def get_text_only(self, image_path: Union[str, Path]) -> str:
        """
        Extract only the text content (no bounding boxes).
        
        Args:
            image_path: Path to image file
            
        Returns:
            Concatenated text string
        """
        results = self.extract_text(image_path, return_confidence=False)
        texts = [r['text'] for r in results]
        return ' '.join(texts)
    
    def save_results(self, image_path: Union[str, Path],
                    output_path: Union[str, Path], format: str = 'json'):
        """
        Save OCR results to file.
        
        Args:
            image_path: Path to input image
            output_path: Path to output file
            format: Output format ('json' or 'txt')
        """
        from shared import save_json
        
        results = self.extract_text(image_path)
        
        if format == 'json':
            # Convert numpy arrays to lists for JSON serialization
            json_results = []
            for r in results:
                json_r = {
                    'text': r['text'],
                    'bbox': r['bbox'].tolist()
                }
                if 'conf' in r:
                    json_r['conf'] = float(r['conf'])
                json_results.append(json_r)
            
            save_json(json_results, str(output_path))
        
        elif format == 'txt':
            with open(output_path, 'w', encoding='utf-8') as f:
                for r in results:
                    f.write(f"{r['text']}\n")
        
        self.logger.info(f"Saved results to {output_path}")


def main():
    """Example usage of OCR Reader."""
    import argparse
    
    parser = argparse.ArgumentParser(description='OCR Text Extraction')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output', type=str, help='Path to output file')
    parser.add_argument('--visualize', type=str, help='Path to save visualization')
    parser.add_argument('--languages', nargs='+', default=['en'], help='Language codes')
    parser.add_argument('--gpu', action='store_true', help='Use GPU')
    parser.add_argument('--config', type=str, help='Path to config file')
    
    args = parser.parse_args()
    
    # Initialize reader
    reader = OCRReader(
        languages=args.languages,
        gpu=args.gpu,
        config_path=args.config
    )
    
    # Extract text
    results = reader.extract_text(args.image)
    
    # Print results
    print(f"\nExtracted {len(results)} text regions:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Text: {result['text']}")
        print(f"   Confidence: {result.get('conf', 'N/A')}")
        print(f"   Bbox: {result['bbox']}")
    
    # Save results
    if args.output:
        reader.save_results(args.image, args.output, format='json')
    
    # Visualize
    if args.visualize:
        reader.visualize_detections(args.image, args.visualize)


if __name__ == '__main__':
    main()

