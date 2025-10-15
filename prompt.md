# 🧠 **Portfolio Project Prompt: Post-OCR Intelligence Benchmark**

> **Goal:** Build a complete, reproducible workspace to benchmark **Post-OCR Correction** and **Layout Refinement** using **BERT**, **COBERT**, and **Faster R-CNN**, applied to real or synthetic OCR datasets.
> The system should handle **OCR → correction → evaluation** end-to-end and visualize improvement in text accuracy and bounding box precision.

---

## 🏗️ PROJECT STRUCTURE

Create a repository named:

```
post_ocr_intelligence_benchmark/
```

Project layout:

```
post_ocr_intelligence_benchmark/
 ├── README.md
 ├── requirements.txt
 ├── docker-compose.yml
 ├── .env.example
 ├── data/
 │    ├── raw_images/
 │    ├── ocr_texts/
 │    ├── ground_truth/
 │    └── annotations/
 ├── shared/
 │    ├── metrics.py
 │    ├── utils.py
 │    ├── visualization.py
 │    └── config.yaml
 ├── modules/
 │    ├── ocr_reader/
 │    ├── text_correction_bert/
 │    ├── text_correction_cobert/
 │    ├── layout_refinement_fasterrcnn/
 │    └── evaluation/
 ├── notebooks/
 │    ├── benchmark_pipeline.ipynb
 │    └── compare_models.ipynb
 └── streamlit_app/
      └── app.py
```

---

## ⚙️ CORE COMPONENTS

### **1️⃣ OCR Reader Module**

**Folder:** `modules/ocr_reader/`
**Purpose:** Extract noisy OCR text and bounding boxes.

```python
# ocr_reader.py
import easyocr
import cv2

def extract_text(image_path):
    reader = easyocr.Reader(['en'])
    results = reader.readtext(image_path)
    return [{"text": t, "bbox": b, "conf": c} for (b, t, c) in results]
```

* Dataset: “Kaggle Scanned Receipts OCR Dataset” or ICDAR 2019 Scene Text.
* Output: OCR text (noisy), bounding boxes, confidence scores.

---

### **2️⃣ Text Correction Modules**

You’ll build **two competing correction models** under `modules/`:

* `text_correction_bert/` → BERT or DeBERTa baseline
* `text_correction_cobert/` → Character-Oriented BERT (COBERT)

#### (a) **BERT Correction**

```python
# train_bert.py
from transformers import BertTokenizer, BertForMaskedLM, Trainer, TrainingArguments
...
```

**Tasks:**

* Fine-tune `bert-base-uncased` on paired noisy-clean text (Kaggle “OCR Post Correction Dataset”).
* Implement functions:

  * `levenshtein_distance`
  * `character_error_rate`
  * `word_error_rate`
  * `bleu_score`

#### (b) **COBERT Correction**

```python
# cobert_model.py
# Extend BERT embedding layer for char-level representation
class COBERT(BertForMaskedLM):
    ...
```

**Features:**

* Character-level tokenizer
* Weighted loss for OCR-type character confusion (e.g. O↔0, I↔l)
* Supports multilingual text (e.g., Vietnamese OCR)

**Output:** both models export `.pt` weights for downstream benchmarking.

---

### **3️⃣ Layout Refinement (Faster R-CNN)**

**Folder:** `modules/layout_refinement_fasterrcnn/`

**Goal:** Refine bounding box predictions from OCR to improve localization.

```python
# train_faster_rcnn.py
from torchvision.models.detection import fasterrcnn_resnet50_fpn
...
```

**Datasets:**

* “ICDAR 2019 Scene Text” or “Kaggle Text Detection OCR Dataset”

**Pipeline:**

* Train Faster R-CNN on bounding box labels
* Evaluate IoU, precision@IoU, recall
* Visualize improvement vs raw OCR boxes

---

### **4️⃣ Evaluation Module**

**Folder:** `modules/evaluation/`

**Goal:** Unified metrics + visual comparison

```python
# evaluate.py
from shared.metrics import char_error_rate, word_error_rate, iou
def evaluate_pipeline(ocr_out, corrected_texts, refined_boxes, ground_truth):
    ...
```

**Metrics:**

* Text: CER, WER, BLEU, Levenshtein distance
* Layout: IoU, Precision@IoU, Recall
* Summary: pandas DataFrame + heatmap (Seaborn)

---

### **5️⃣ Streamlit App**

**Folder:** `streamlit_app/`

**Goal:** Interactive demo (upload → OCR → Correction → Evaluation → Visualization)

* Upload scanned image (JPG/PDF)
* Run EasyOCR → BERT/COBERT correction
* Optional Faster R-CNN refinement
* Display side-by-side panels:

  * Original OCR text
  * Corrected text
  * Evaluation scores (CER/WER)
  * Visualization of refined bounding boxes

---

## 🧮 SHARED METRICS

`shared/metrics.py`

```python
def levenshtein(a, b): ...
def char_error_rate(pred, ref): ...
def word_error_rate(pred, ref): ...
def iou(boxA, boxB): ...
```

`shared/config.yaml`

```yaml
device: "cuda"
batch_size: 8
epochs: 5
learning_rate: 3e-5
```

---

## 🐳 DOCKER COMPOSE

```yaml
version: "3.9"
services:
  bert:
    build: ./modules/text_correction_bert
    volumes: [ "./data:/app/data" ]
    command: ["python", "train_bert.py"]

  cobert:
    build: ./modules/text_correction_cobert
    volumes: [ "./data:/app/data" ]
    command: ["python", "train_cobert.py"]

  fasterrcnn:
    build: ./modules/layout_refinement_fasterrcnn
    volumes: [ "./data:/app/data" ]
    command: ["python", "train_faster_rcnn.py"]

  app:
    build: ./streamlit_app
    ports: [ "8501:8501" ]
    command: ["streamlit", "run", "app.py"]
```

---

## 🧠 BENCHMARK PIPELINE (Notebook)

`notebooks/benchmark_pipeline.ipynb`

* Load sample OCR dataset
* Run 3 models:

  * Raw OCR
  * BERT Correction
  * COBERT Correction
  * Faster R-CNN Layout Refinement
* Compare metrics and visualize results

Output:
| Model | CER ↓ | WER ↓ | BLEU ↑ | IoU ↑ | Runtime |
|--------|-------|-------|--------|--------|
| OCR Raw | 0.27 | 0.31 | 0.54 | 0.62 | — |
| BERT | 0.18 | 0.22 | 0.74 | — | 1x |
| COBERT | 0.15 | 0.19 | 0.81 | — | 1.2x |
| Faster R-CNN | — | — | — | 0.79 | 1.5x |

---

## 🧩 GOALS & OUTCOME

* Evaluate **how much text correction (BERT/COBERT)** improves raw OCR text accuracy
* Evaluate **how much Faster R-CNN** improves OCR bounding box precision
* Present results in Streamlit dashboard
* Prepare for portfolio with reproducible notebooks + visualizations

---

## 📚 Recommended Datasets

* Kaggle “Scanned Receipts OCR Dataset”
* Kaggle “OCR Post Correction Dataset”
* ICDAR 2019 Scene Text Dataset
* Optional: generate synthetic OCR noise via `textaugment` or `nlpaug`

---

## 🧠 Suggested Stack

* Python 3.10+
* PyTorch 2.0+
* Transformers (Hugging Face)
* EasyOCR or PaddleOCR
* Streamlit
* OpenCV, Matplotlib, Seaborn
* WandB (optional logging)

---

## 🏁 Deliverables

* 1 unified repo
* 4 modular components (OCR, BERT, COBERT, Faster R-CNN)
* End-to-end reproducible notebook
* Streamlit app
* Comparative benchmarks (metrics table + visualization)

---

### 💡 Prompt Usage

Paste this entire prompt into **Claude** or **Cursor AI**, and it will scaffold:

1. All directory structure
2. Source code templates
3. Docker config + requirements
4. Example notebook & demo app

Then you can:

* Connect to Kaggle API for datasets
* Train and benchmark all models
* Deploy Streamlit app on Streamlit Cloud or Hugging Face Spaces

---

### ⚙️ Optional Extension

Add a data augmentation module `modules/ocr_noise_augmentor/` to synthetically generate OCR-like noise:

* Random character swaps, missing glyphs, blur effects (via OpenCV)
* Automatically used to expand the training dataset for correction models.