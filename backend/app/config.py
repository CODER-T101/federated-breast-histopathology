"""Central configuration for the whole project.

Every training script, the Flower server/clients, the training manager and the
API read their settings from here, so a value only has to change in one place.
Any field can be overridden with an environment variable prefixed ``FBCA_``
(for example ``FBCA_NUM_ROUNDS=10``) or in the project ``.env`` file.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FBCA_",
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    # ------------------------------------------------------------------ paths
    project_root: Path = PROJECT_ROOT
    raw_dataset_root: Path = (
        PROJECT_ROOT / "data" / "raw" / "BreaKHis" / "BreaKHis_v1"
        / "histology_slides" / "breast"
    )
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    # Simulated hospital network: one isolated folder per hospital holding
    # only that hospital's images (see app.simulation.network).
    simulation_dir: Path = PROJECT_ROOT / "simulation"

    # ------------------------------------------------------------ data split
    split_version: str = "patient_v1"
    num_folds: int = 5
    # Fold used for the default train/validation/test files:
    # test = fold k, validation = fold (k + 1) % num_folds, train = the rest.
    holdout_fold: int = 0
    seed: int = 42

    # ------------------------------------------------------------ federation
    num_hospitals: int = 3
    # Address hospitals connect to. The server listens on server_bind_host
    # when set (e.g. 0.0.0.0 inside a container), otherwise on server_host.
    server_host: str = "127.0.0.1"
    server_bind_host: str | None = None
    server_port: int = 8080
    dp_server_port: int = 8081

    # Docker runtime for the simulated network (app.simulation.docker).
    docker_image: str = "fbca-federated:latest"
    docker_project: str = "fbca-sim"
    docker_gpu: bool = True

    # The training budget is shared by centralized and federated training so
    # the two are directly comparable:
    #   * ``warmup_rounds`` rounds/epochs train only the classifier head;
    #   * the remaining rounds fine-tune DenseBlock4 + the classifier.
    num_rounds: int = 8
    warmup_rounds: int = 2
    local_epochs: int = 1
    head_learning_rate: float = 1e-3
    finetune_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    num_workers: int = 0
    fedprox_mu: float = 0.0

    # The checkpoint kept is the one with the best value of this validation
    # metric. Specimen-level log loss is continuous, so it is far less noisy
    # than F1 or accuracy on a validation set of a dozen specimens.
    selection_metric: str = "log_loss"
    # How the decision threshold is chosen:
    #   "fixed"       - always ``fixed_threshold`` (default). Training samples
    #                   classes equally, so 0.5 matches the model's balanced prior.
    #   "youden"      - best sensitivity + specificity on validation;
    #   "sensitivity" - highest threshold with validation sensitivity >= target.
    # The validation-tuned rules need far more than the ~14 validation patients
    # of one split: on the first real run they chose 0.12 and 0.87 on the same
    # data. Tune thresholds on pooled cross-validation predictions instead.
    threshold_strategy: str = "fixed"
    fixed_threshold: float = 0.5
    target_sensitivity: float = 0.95
    eval_crops: int = 3
    bootstrap_samples: int = 2000

    # ------------------------------------------------- differential privacy
    dp_sample_rate: float = 0.25
    dp_target_epsilon: float = 8.0
    dp_delta: float = 1e-5
    dp_max_grad_norm: float = 1.0
    dp_learning_rate: float = 1e-3
    dp_rounds: int = 5
    dp_local_epochs: int = 1

    # ---------------------------------------------------------------- serving
    # Optional explicit checkpoint for the predictions API. When unset, the
    # API uses artifacts/checkpoints/serving.json, which the training manager
    # updates after every successful run.
    serve_checkpoint: Path | None = None

    # ------------------------------------------------------- derived values
    @property
    def checkpoints_dir(self) -> Path:
        return self.artifacts_dir / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.artifacts_dir / "metrics"

    @property
    def training_dir(self) -> Path:
        return self.artifacts_dir / "training"

    @property
    def manifest_path(self) -> Path:
        return self.processed_dir / "breakhis_manifest.csv"

    @property
    def folds_path(self) -> Path:
        return self.processed_dir / "patient_folds.csv"

    @property
    def split_info_path(self) -> Path:
        return self.processed_dir / "split_info.json"

    @property
    def serving_pointer_path(self) -> Path:
        return self.checkpoints_dir / "serving.json"

    @property
    def server_address(self) -> str:
        return f"{self.server_host}:{self.server_port}"

    @property
    def dp_server_address(self) -> str:
        return f"{self.server_host}:{self.dp_server_port}"

    @property
    def server_bind_address(self) -> str:
        return f"{self.server_bind_host or self.server_host}:{self.server_port}"

    @property
    def dp_server_bind_address(self) -> str:
        return f"{self.server_bind_host or self.server_host}:{self.dp_server_port}"

    def split_csv(self, split: str) -> Path:
        return self.processed_dir / f"{split}.csv"

    def hospital_csv(self, hospital_id: int, partition: str) -> Path:
        partition = normalize_partition(partition)
        suffix = "" if partition == "iid" else f"_{partition}"
        return self.processed_dir / f"hospital_{hospital_id}{suffix}.csv"


PARTITIONS = ("iid", "label_skew", "feature_skew")
PARTITION_ALIASES = {"non_iid": "label_skew"}


def normalize_partition(partition: str) -> str:
    partition = PARTITION_ALIASES.get(partition, partition)
    if partition not in PARTITIONS:
        raise ValueError(
            f"Unknown partition {partition!r}; expected one of "
            f"{PARTITIONS + tuple(PARTITION_ALIASES)}."
        )
    return partition


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
