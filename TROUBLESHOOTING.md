# Troubleshooting Guide

## Common Issues and Solutions

### 1. Module Import Errors

**Symptom:** `ModuleNotFoundError` when running scripts

**Solution:**
```bash
# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; import transformers; import easyocr; print('All imports OK')"
```

### 2. NLTK Data Missing

**Symptom:** `LookupError: Resource punkt not found`

**Solution:**
```python
import nltk
nltk.download('punkt')
```

This is automatically handled in `shared/metrics.py` on first run.

### 3. Browser Not Opening on WSL

**Symptom:** `gio: Operation not supported` when starting Streamlit

**Solution:**  
This is normal on WSL. Manually open your browser to:
```
http://localhost:8501
```

### 4. CUDA/GPU Issues

**Symptom:** CUDA errors or GPU not available

**Solution:**  
The app defaults to CPU mode. No action needed. If you want GPU:
```python
# In streamlit_app/app.py, line 80
models['ocr'] = OCRReader(confidence_threshold=ocr_confidence, gpu=True)
```

### 5. Model Not Found Warnings

**Symptom:** "Model not trained yet" info messages

**Solution:**  
This is expected before training. The app shows raw OCR output. To train models:
```bash
# Train BERT
python modules/text_correction_bert/train_bert.py --data_path data/train.txt

# Train COBERT
python modules/text_correction_cobert/train_cobert.py --data_path data/train.txt

# Train Faster R-CNN
python modules/layout_refinement_fasterrcnn/train_faster_rcnn.py --data_dir data/layout
```

### 6. Test Failures

**Symptom:** Tests fail after code changes

**Solution:**
```bash
# Run tests with verbose output
python run_tests.py

# Run specific test file
python -m pytest tests/test_shared.py -v
```

### 7. Docker Issues

**Symptom:** Docker containers fail to build or run

**Solution:**
```bash
# Clean rebuild
docker-compose down -v
docker-compose build --no-cache
docker-compose up

# Check logs
docker-compose logs streamlit
```

### 8. Memory Errors

**Symptom:** Out of memory when training

**Solution:**
Reduce batch size in `shared/config.yaml`:
```yaml
batch_size: 8  # Default is 16
```

### 9. Port Already in Use

**Symptom:** `Address already in use` for port 8501

**Solution:**
```bash
# Kill existing process
lsof -ti:8501 | xargs kill -9

# Or use different port
streamlit run streamlit_app/app.py --server.port 8502
```

### 10. Image Processing Errors

**Symptom:** Errors when uploading images

**Solution:**
- Ensure image is in supported format (JPEG, PNG, etc.)
- Check image is not corrupted
- Try smaller image size if very large

## Getting Help

If you encounter issues not listed here:

1. Check the [README.md](README.md) for setup instructions
2. Review [SETUP.md](SETUP.md) for detailed installation steps
3. Look at example scripts in `examples/` directory
4. Check test files in `tests/` for usage examples

## Reporting Bugs

When reporting issues, include:
- Error message and full traceback
- Python version: `python --version`
- Package versions: `pip freeze`
- OS and environment details
- Steps to reproduce
