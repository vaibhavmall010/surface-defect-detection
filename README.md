# In-line Surface Defect Detection for Series Production

End-to-end computer-vision system that classifies steel-surface defects for
quality assessment in series production. Built to demonstrate the full path a
research idea takes toward in-line deployment: data handling, deep-learning
model training with experiment tracking, a served inference API, a prototype
UI, tests, and containerisation.

## Why this project

Manufacturing quality control is shifting from reactive post-process inspection
toward in-line assessment, where a model evaluates each part as it is produced.
This project implements that pattern for optical surface inspection: a camera
captures a surface image and a convolutional network assigns a defect class in
real time, with a measured inference latency suitable for line-side use.

It is a companion to my sensor-based work on predictive quality (my M.Sc.
thesis predicts geometric quality features from in-process CNC milling signals).
Together they cover the two dominant data modalities in production quality
assurance: time-series sensor signals and images. Quality can be assessed both
from how a part is made and from how its surface looks.

## Defect classes

Modelled on the NEU Surface Defect Database, a standard public benchmark of
hot-rolled steel strip defects with six categories: crazing, inclusion,
patches, pitted surface, rolled-in scale, and scratches.

## Architecture

```
Surface image
    |
    v
Preprocessing (resize, normalise)  ->  src/transforms.py
    |
    v
CNN classifier (PyTorch)           ->  src/model.py
    |                                   compact CNN (default) or ResNet-18
    v
Prediction + confidence + latency  ->  src/inference.py
    |
    +--> FastAPI service (/predict)  ->  api/main.py       in-line serving
    +--> Streamlit prototype UI      ->  demo/app.py       demonstrate to teams
    +--> MLflow experiment tracking  ->  src/train.py      research iteration
```

## Key features

- Deep-learning image classification in PyTorch, with a compact CNN tuned for
  low-latency in-line inference (about 24,000 parameters) and an optional
  ResNet-18 transfer-learning variant when accuracy is prioritised over
  latency. The ResNet-18 starts from ImageNet weights; its first layer is
  converted to single-channel input by averaging the pretrained RGB filters.
- MLflow experiment tracking of parameters, per-epoch and final metrics, and
  the trained model file.
- FastAPI inference service exposing `/predict`, `/health`, and `/classes`,
  returning the predicted class, confidence, per-class probabilities, and
  measured inference latency in milliseconds.
- Streamlit prototype UI for demonstrating the model to production teams.
- Evaluation script producing a per-class classification report and a
  confusion matrix, the artifacts a process engineer uses to decide which
  defect classes are safe to automate and which still need human review.
- Full pytest suite covering data indexing, model shapes, the training loop,
  inference, and every API endpoint.
- Dockerised API and demo with a GitHub Actions CI pipeline.
- Runs offline: if the real dataset is not present, a deterministic synthetic
  generator produces class-correlated textures so the entire pipeline, tests,
  and container are demonstrable without a large download.

## Quickstart

```bash
# 1. Install
pip install -r requirements-dev.txt

# 2. Train (uses synthetic data if data/ is empty)
python -m src.train
# or the pretrained ResNet-18 variant:
python -c "from src.train import TrainConfig, train; train(TrainConfig(model_name='resnet18'))"

# 3. Evaluate on the held-out validation images only: writes the confusion
#    matrix and classification report to artifacts/
PYTHONPATH=. python scripts/evaluate.py

# 4. Serve the API
uvicorn api.main:app --reload

# 5. Run the prototype UI
streamlit run demo/app.py
```

Query the API:

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@path/to/surface.png"
```

## Using the real dataset

The synthetic generator exists only so the project runs anywhere. For real
results, obtain the NEU Surface Defect Database from a public source and
arrange it as one directory per class:

```
data/
    crazing/*.bmp
    inclusion/*.bmp
    patches/*.bmp
    pitted_surface/*.bmp
    rolled-in_scale/*.bmp
    scratches/*.bmp
```

Then verify the layout:

```bash
PYTHONPATH=. python scripts/download_data.py --verify
```

## Docker

```bash
docker compose up --build
# API  -> http://localhost:8000/docs
# Demo -> http://localhost:8501
```

## Testing

```bash
pytest tests/ -v
```

The suite trains a small model on synthetic data and asserts it beats random,
so a passing run also proves the pipeline learns, not just that it executes.

## Project layout

```
src/         dataset, transforms, model, training, inference
api/         FastAPI inference service
demo/        Streamlit prototype UI
scripts/     evaluation and dataset helpers
tests/       pytest suite
docker/      Dockerfiles for API and demo
```

## Notes on scope

This is a portfolio project. The synthetic fallback is a scaffold, not a
scientific dataset; reported synthetic accuracy is not a claim about real
NEU performance. The engineering around the model - tracking, serving, testing,
evaluation, containerisation - is the point, and it transfers directly to a
real dataset by dropping images into `data/`.

## License

MIT
