# Predictions module update

- Adds a FastAPI image inference endpoint backed by the existing federated DenseNet121 checkpoint.
- Uses the project's existing `get_evaluation_transforms()` preprocessing (224x224, RGB, ImageNet normalization).
- Adds checkpoint status and a Predictions upload/result interface to the React dashboard.
- Does not retrain, overwrite, or alter any checkpoint.
- Limits uploads to JPG/PNG/WEBP and 10 MB.
- Research prototype only; not for clinical diagnosis.

See `INSTALLATION.md` for overlay instructions.
