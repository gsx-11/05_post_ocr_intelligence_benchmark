# OCR Reader Module

This module provides OCR text extraction functionality using EasyOCR.

## Features

- Extract text and bounding boxes from images
- Support for multiple languages
- GPU acceleration
- Confidence filtering
- Batch processing
- Visualization of detections

## Usage

### Basic Usage

```python
from modules.ocr_reader import OCRReader

# Initialize reader
reader = OCRReader(languages=['en'], gpu=True)

# Extract text from image
results = reader.extract_text('path/to/image.jpg')

for result in results:
    print(f"Text: {result['text']}")
    print(f"Confidence: {result['conf']}")
    print(f"Bounding Box: {result['bbox']}")
```

### Command Line

```bash
python ocr_reader.py --image path/to/image.jpg --output results.json --visualize output.jpg
```

### With Configuration File

```python
reader = OCRReader(config_path='shared/config.yaml')
results = reader.extract_text('image.jpg')
```

## Output Format

Each detection contains:
- `text`: Extracted text string
- `bbox`: Bounding box coordinates [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
- `conf`: Confidence score (0.0 to 1.0)

## Supported Languages

EasyOCR supports 80+ languages. Common ones:
- English: 'en'
- Chinese: 'ch_sim', 'ch_tra'
- Vietnamese: 'vi'
- Spanish: 'es'
- French: 'fr'

See [EasyOCR documentation](https://www.jaided.ai/easyocr/) for full list.

