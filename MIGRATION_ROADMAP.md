# Migration Roadmap — Automated Car Damage Assessment

## Executive Summary

The original project is a Jupyter-notebook-based ML pipeline built circa 2018–2019 using
standalone Keras 2.2 / TensorFlow 1.x. The web layer (Flask app + HTML templates) was
never uploaded — only the training notebooks exist. This migration:

1. Rewrites the entire codebase for Python 3.12+ / TensorFlow 2.x / tf.keras.
2. Rebuilds the missing Flask web application from the demo GIF as reference.
3. Introduces modular architecture, proper error handling, logging, and config management.
4. Preserves 100% feature parity with all four pipeline stages.

---

## Dependency Replacement Table

| Original | Reason Outdated | Replacement | Notes |
|---|---|---|---|
| `keras` (standalone) | Deprecated; merged into TensorFlow | `tensorflow.keras` (tf 2.15+) | Drop-in for most APIs |
| `keras.utils.np_utils` | Removed in Keras 3 | `tensorflow.keras.utils` | Same function signatures |
| `model.fit_generator()` | Removed in TF 2.x | `model.fit()` with generators | Generators work natively |
| `model.predict_generator()` | Removed in TF 2.x | `model.predict()` | Direct replacement |
| `hist['acc']` / `hist['val_acc']` | Key renamed in Keras 2.3+ | `hist['accuracy']` / `hist['val_accuracy']` | Monitor param also updated |
| `monitor='val_acc'` in ModelCheckpoint | Key renamed | `monitor='val_accuracy'` | |
| `optimizers.SGD(lr=...)` | `lr` param renamed | `optimizers.SGD(learning_rate=...)` | Minor param rename |
| `h5py` (direct) | Only needed as Keras backend | Handled internally by TF/Keras | Remove explicit import |
| `urllib.request.urlretrieve` | Works but no error handling | `requests` library | Better error handling, timeouts |
| Jupyter notebooks as app entry | Not deployable | Flask application factory pattern | Proper WSGI app |
| Hardcoded hyperparameters | Not configurable | `python-dotenv` + `.env` file | Environment-based config |
| No logging | Silent failures | Python `logging` + `structlog` | Structured JSON logs |
| No input validation | Security risk | `Pillow` validation + file type checks | Reject non-images |
| Single monolithic script | Hard to test/maintain | Modular package structure | Separation of concerns |
| No tests | No quality assurance | `pytest` + `pytest-flask` | Unit + integration tests |

---

## Architecture Plan

```
cardamage/
├── app/
│   ├── __init__.py          # Flask application factory
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # /assess, /health endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── pipeline.py      # Assembled 4-stage pipeline
│   │   └── predictor.py     # Per-stage prediction logic
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py        # Model loading + caching
│   └── utils/
│       ├── __init__.py
│       ├── image.py         # Image preprocessing helpers
│       └── validation.py    # Input sanitization
├── static/
│   ├── css/main.css
│   ├── js/main.js
│   └── uploads/             # Temp uploaded images (gitignored)
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
├── tests/
│   ├── conftest.py
│   ├── test_pipeline.py
│   ├── test_api.py
│   └── test_image_utils.py
├── scripts/
│   ├── train_pipe2.py       # Standalone training scripts (replaces notebooks)
│   ├── train_pipe3_loc.py
│   ├── train_pipe3_sev.py
│   └── build_cat_list.py
├── data/                    # Model weights (gitignored, download separately)
│   └── sample_images/
├── .env.example
├── .gitignore
├── config.py
├── run.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Pipeline Preservation Mapping

| Original Notebook | Modernized File | Functionality |
|---|---|---|
| `01-pipe_1-car_check.ipynb` | `app/core/predictor.py::pipe1()` + `scripts/build_cat_list.py` | VGG16 ImageNet car category check |
| `02-pipe_2-damaged_or_not.ipynb` | `app/core/predictor.py::pipe2()` + `scripts/train_pipe2.py` | Binary: damaged vs whole |
| `03-pipe_3_1-damage_location.ipynb` | `app/core/predictor.py::pipe3_loc()` + `scripts/train_pipe3_loc.py` | 3-class: front/rear/side |
| `04-pipe_3_2-damage_severity.ipynb` | `app/core/predictor.py::pipe3_sev()` + `scripts/train_pipe3_sev.py` | 3-class: minor/moderate/severe |
| `05-pipeline.ipynb` | `app/core/pipeline.py::run_pipeline()` | Full assembled pipeline |
| Missing Flask app | `app/__init__.py` + `app/api/routes.py` | Web interface + REST API |
