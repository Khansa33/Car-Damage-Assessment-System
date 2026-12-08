# Automated Car Damage Assessment v2.0

> A modernized, production-ready deep learning pipeline that classifies vehicle damage via a four-stage CNN architecture. Built on TensorFlow 2 / tf.keras, Flask 3, and Python 3.11+.

---

## What This Does

A user uploads a photo of a damaged car. The system runs it through four sequential checks:

| Stage | Gate | Output |
|---|---|---|
| **Pipe 1** | Is this a car? | VGG16 ImageNet category match |
| **Pipe 2** | Is it damaged? | Binary classifier (damaged / whole) |
| **Pipe 3.1** | Where is the damage? | front / rear / side |
| **Pipe 3.2** | How severe? | minor / moderate / severe |

---

## Modernization Summary

| Was (2018 original) | Now (v2.0) |
|---|---|
| Standalone `keras` package (abandoned) | `tensorflow.keras` (TF 2.16+) |
| `model.fit_generator()` (removed) | `model.fit()` with generators |
| `model.predict_generator()` (removed) | `model.predict()` |
| `monitor='val_acc'` (renamed) | `monitor='val_accuracy'` |
| `hist['acc']` key (renamed) | `hist['accuracy']` |
| `optimizers.SGD(lr=...)` (renamed) | `optimizers.SGD(learning_rate=...)` |
| `urllib.request.urlretrieve` (no timeout) | `requests` with timeout + size limit |
| Jupyter notebooks as the app | Modular Flask 3 application factory |
| Hardcoded paths in notebook cells | `.env` + `config.py` |
| `print()` for debugging | `structlog` structured JSON logging |
| No input validation | `Pillow`-based image verification |
| No tests | `pytest` suite with mocked models |
| Typos: `Ture`, `heatmap_laebls` | Fixed |

---

## Project Structure

```
cardamage/
├── app/
│   ├── __init__.py          # Flask application factory
│   ├── views.py             # HTML page routes
│   ├── api/
│   │   └── routes.py        # /api/assess/upload, /api/assess/url, /api/health
│   ├── core/
│   │   ├── pipeline.py      # Assembled 4-stage pipeline
│   │   └── predictor.py     # pipe1(), pipe2(), pipe3_loc(), pipe3_sev()
│   ├── models/
│   │   └── loader.py        # Lazy model loading with thread-safe cache
│   └── utils/
│       └── image.py         # Image load, preprocess, validate
├── static/
│   ├── css/main.css
│   └── js/{main,assess}.js
├── templates/
│   ├── base.html
│   ├── index.html           # Landing page
│   └── assess.html          # Assessment submission
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_pipeline.py
│   └── test_image_utils.py
├── scripts/
│   ├── build_cat_list.py    # Replaces notebook 01
│   ├── train_pipe2.py       # Replaces notebook 02
│   ├── train_pipe3_loc.py   # Replaces notebook 03
│   └── train_pipe3_sev.py   # Replaces notebook 04
├── data/
│   ├── models/              # Trained .h5 files (gitignored)
│   ├── pipe1/               # Car images for category list building
│   ├── pipe2/               # damaged/ and whole/ training images
│   ├── pipe3_loc/           # front/ rear/ side/ training images
│   └── pipe3_sev/           # minor/ moderate/ severe/ training images
├── config.py
├── run.py
├── requirements.txt
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## Installation

### 1. Prerequisites

- Python 3.11 or 3.12 (recommended)
- pip 23+
- ~4 GB disk space (for VGG16 weights + datasets)

### 2. Clone / set up environment

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env — at minimum set SECRET_KEY for production
```

---

## Dataset Setup

Collect images and place them in the following folder structure:

```
data/
├── pipe1/                       ← Any car images (used to build cat list)
│   └── *.jpg
├── pipe2/
│   ├── training/
│   │   ├── damaged/             ← ~912 damaged car images
│   │   └── whole/               ← ~912 undamaged car images
│   └── validation/
│       ├── damaged/             ← ~224 images
│       └── whole/               ← ~224 images
├── pipe3_loc/
│   ├── training/
│   │   ├── front/               ← ~416 images
│   │   ├── rear/                ← ~288 images
│   │   └── side/                ← ~272 images
│   └── validation/
│       ├── front/  rear/  side/
└── pipe3_sev/
    ├── training/
    │   ├── minor/               ← ~277 images
    │   ├── moderate/            ← ~314 images
    │   └── severe/              ← ~385 images
    └── validation/
        ├── minor/  moderate/  severe/
```

**Recommended dataset sources:**
- [Kaggle: Car Damage Detection Dataset](https://www.kaggle.com/datasets/anujms/car-damage-detection)
- [Stanford Cars Dataset](http://ai.stanford.edu/~jkrause/cars/car_dataset.html) (for undamaged cars)
- Google Images via [gallery-dl](https://github.com/mikf/gallery-dl)

---

## Training the Models

Run training scripts **in order**. Each produces a `.h5` model file in `data/models/`.

```bash
# Step 1 — Build the VGG16 car category list
python scripts/build_cat_list.py --data-dir data/pipe1

# Step 2 — Train Pipe 2 (damaged vs. whole)
python scripts/train_pipe2.py --epochs 50 --batch-size 16

# Step 3 — Train Pipe 3.1 (front / rear / side)
python scripts/train_pipe3_loc.py --epochs 50 --batch-size 16

# Step 4 — Train Pipe 3.2 (minor / moderate / severe)
python scripts/train_pipe3_sev.py --epochs 50 --batch-size 16
```

Training produces these files under `data/models/`:

```
data/models/
├── vgg16_cat_list.pkl
├── pipe2_ft_model.h5
├── pipe3_loc_ft_model.h5
├── pipe3_sev_ft_model.h5
└── *_metrics.png              ← Training curve plots
```

Training time: ~2–6 hours per model on CPU; ~20–40 minutes on GPU.

---

## Running the Application

```bash
# Development server
python run.py

# With custom host/port
python run.py --host 0.0.0.0 --port 5001
```

Open http://127.0.0.1:5000 in your browser.

---

## API Reference

### `GET /api/health`
Returns service status and model availability.

```json
{
  "status": "ok",
  "models": { "pipe2": true, "pipe3_loc": true, "pipe3_sev": true, "cat_list": true },
  "version": "2.0.0"
}
```

### `POST /api/assess/upload`
**Body:** `multipart/form-data` with field `image` (JPEG/PNG/WEBP, max 16 MB)

### `POST /api/assess/url`
**Body:** `application/json` → `{ "url": "https://..." }`

**Response (both endpoints):**
```json
{
  "success": true,
  "error": null,
  "stage_reached": 4,
  "is_car": true,
  "is_damaged": true,
  "detected_car_category": "sports_car",
  "location": "front",
  "location_confidence": 0.87,
  "location_probabilities": { "front": 0.87, "rear": 0.08, "side": 0.05 },
  "severity": "moderate",
  "severity_confidence": 0.73,
  "severity_probabilities": { "minor": 0.12, "moderate": 0.73, "severe": 0.15 }
}
```

---

## Running Tests

```bash
# Run full test suite
pytest

# With coverage report
pytest --cov=app --cov-report=term-missing

# Run only API tests
pytest tests/test_api.py -v
```

Tests use mock models — **no real model weights required** to run the test suite.

---

## Production Deployment

### Using Gunicorn (recommended)

```bash
pip install gunicorn
gunicorn "app:create_app()" --workers 2 --bind 0.0.0.0:8000
```

> **Note:** Use `--workers 1` if GPU memory is limited — each worker loads all models independently.

### Environment variables for production

```bash
FLASK_ENV=production
SECRET_KEY=<strong-random-key>    # Required — never use the default
LOG_FORMAT=json
LOG_LEVEL=WARNING
```

### Docker (optional)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["gunicorn", "run:app", "--bind", "0.0.0.0:8000", "--workers", "1"]
```

---

## Testing Plan — Verifying Identical Behavior to Original

| Test | Original behavior | Modernized behavior | Verified by |
|---|---|---|---|
| Car not in image | Returns "not a car" message | `is_car=False`, `error` message | `test_pipeline.py::TestPipe1` |
| Car present, undamaged | Returns "no damage found" message | `is_damaged=False`, `error` message | `test_pipeline.py::TestPipe2` |
| Damaged car, front | Returns "front" | `location="front"` | `test_pipeline.py::TestPipe3Loc` |
| Damaged car, moderate | Returns "moderate" | `severity="moderate"` | `test_pipeline.py::TestPipe3Sev` |
| Invalid file upload | Rejects silently | HTTP 400 + error message | `test_api.py::TestAssessUpload` |
| File upload accepted | Runs pipeline | HTTP 200 + full result | `test_api.py` |
| Probability sum | Not tested in original | All 3-class sums ≈ 1.0 | `test_api.py` |
| Confidence range | Not tested in original | 0.0 ≤ conf ≤ 1.0 | `test_api.py` |

---

## .gitignore

```
.env
.venv/
__pycache__/
*.pyc
data/models/
data/pipe*/
static/uploads/
*.h5
*.npy
*.pkl
*.png
.pytest_cache/
```
