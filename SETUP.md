# Setup Guide

Complete setup instructions for the Post-OCR Intelligence Benchmark project.

## System Requirements

### Minimum Requirements
- **OS**: Linux, macOS, or Windows 10/11
- **Python**: 3.10 or higher
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB free space
- **GPU**: CUDA-capable GPU recommended (optional for CPU-only mode)

### Recommended Requirements
- **GPU**: NVIDIA GPU with 8GB+ VRAM
- **CUDA**: 11.7 or higher
- **cuDNN**: 8.0 or higher
- **RAM**: 32GB
- **Storage**: 50GB+ for datasets and models

## Installation Steps

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/post_ocr_intelligence_benchmark.git
cd post_ocr_intelligence_benchmark
```

### 2. Python Environment Setup

#### Option A: Using venv (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

#### Option B: Using conda

```bash
# Create conda environment
conda create -n ocr_bench python=3.10
conda activate ocr_bench
```

### 3. Install Dependencies

```bash
# Install all requirements
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
```

### 4. GPU Setup (Optional but Recommended)

#### Verify CUDA Installation

```bash
nvidia-smi
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

#### Install CUDA Toolkit (if needed)

Visit: https://developer.nvidia.com/cuda-downloads

### 5. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env file
nano .env  # or your preferred editor
```

Edit the following variables:

```bash
# Device configuration
DEVICE=cuda  # or 'cpu' if no GPU

# Training parameters
BATCH_SIZE=8
EPOCHS=5
LEARNING_RATE=3e-5

# Paths
DATA_DIR=./data
MODELS_DIR=./models
LOGS_DIR=./logs
```

### 6. Download Pre-trained Models (Optional)

If using pre-trained models:

```bash
# Create models directory
mkdir -p models/{bert,cobert,faster_rcnn}

# Download from release or your model storage
# Place in respective directories
```

### 7. Prepare Data

```bash
# Create data directories
mkdir -p data/{raw_images,ocr_texts,ground_truth,annotations}

# Download datasets (example: Kaggle)
# Requires Kaggle API setup
pip install kaggle
kaggle datasets download -d <dataset-name>
unzip <dataset-name>.zip -d data/raw_images/
```

### 8. Verify Installation

```bash
# Run installation test
python -c "
import sys
sys.path.append('.')
from modules.ocr_reader import OCRReader
from modules.evaluation import OCRBenchmark
print('✅ All modules imported successfully!')
"
```

## Quick Test

### Test OCR Reader

```bash
python -c "
from modules.ocr_reader import OCRReader
reader = OCRReader(languages=['en'])
print('✅ OCR Reader initialized successfully!')
"
```

### Test Streamlit App

```bash
streamlit run streamlit_app/app.py
# Should open browser at http://localhost:8501
```

### Test Jupyter Notebooks

```bash
jupyter lab
# Open notebooks/benchmark_pipeline.ipynb
```

## Docker Setup (Alternative)

### Install Docker

- **Linux**: Follow [Docker installation guide](https://docs.docker.com/engine/install/)
- **macOS/Windows**: Install [Docker Desktop](https://www.docker.com/products/docker-desktop)

### Build and Run

```bash
# Build all services
docker-compose build

# Run Streamlit app
docker-compose up app

# Run Jupyter
docker-compose up jupyter

# Access:
# - Streamlit: http://localhost:8501
# - Jupyter: http://localhost:8888
```

## Troubleshooting

### Issue: CUDA Out of Memory

**Solution**: Reduce batch size in `shared/config.yaml`:

```yaml
training:
  batch_size: 4  # or smaller
```

### Issue: EasyOCR Installation Fails

**Solution**: Install system dependencies:

```bash
# Ubuntu/Debian
sudo apt-get install -y libgl1-mesa-glx libglib2.0-0

# macOS
brew install glib
```

### Issue: Transformers Version Conflict

**Solution**: Reinstall with specific version:

```bash
pip install transformers==4.30.0 --force-reinstall
```

### Issue: Out of RAM

**Solution**: Use gradient accumulation:

```yaml
training:
  gradient_accumulation_steps: 4
```

## Performance Optimization

### For Training

1. **Use mixed precision training**:
   ```python
   from torch.cuda.amp import autocast, GradScaler
   ```

2. **Enable cudnn benchmarking**:
   ```python
   torch.backends.cudnn.benchmark = True
   ```

3. **Use DataLoader num_workers**:
   ```python
   DataLoader(..., num_workers=4)
   ```

### For Inference

1. **Use model.eval() mode**
2. **Disable gradient computation with torch.no_grad()**
3. **Use batch inference when possible**

## Next Steps

After successful setup:

1. ✅ Train models (see README.md)
2. ✅ Run benchmarks (use notebooks)
3. ✅ Try Streamlit demo
4. ✅ Customize for your use case

## Getting Help

- 📖 Check [README.md](README.md) for usage guide
- 🐛 Report issues on [GitHub Issues](https://github.com/yourusername/post_ocr_intelligence_benchmark/issues)
- 💬 Join discussions on [GitHub Discussions](https://github.com/yourusername/post_ocr_intelligence_benchmark/discussions)

---

**Happy benchmarking! 🚀**

