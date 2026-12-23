"""Run the simulated network as Docker containers: one coordinator and one
container per hospital.

Each hospital container mounts only its own folder of the simulated network,
read-only, at ``/data``. The containers share a private Docker network,
``federation``, and the only thing that crosses it is Flower's model weights
and metrics. The coordinator also mounts the run directory, where it writes
progress, checkpoints and the round history the dashboard reads.

    python -m app.simulation.docker build            # build the image once
    python -m app.simulation.docker compose --run-dir <dir>   # write a compose file
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from app.config import get_settings
from app.simulation.network import SERVER_FOLDER, load_network

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = BACKEND_ROOT / "Dockerfile"

# Settings forwarded into the containers so they train exactly like a local
# run. Paths are deliberately not forwarded: containers see only their mounts.
FORWARDED_SETTINGS = (
    "seed", "split_version", "holdout_fold",
    "num_rounds", "warmup_rounds", "local_epochs", "head_learning_rate",
    "finetune_learning_rate", "weight_decay", "batch_size", "num_workers", "fedprox_mu",
    "selection_metric", "threshold_strategy", "fixed_threshold", "target_sensitivity",
    "eval_crops", "dp_sample_rate", "dp_target_epsilon", "dp_delta", "dp_max_grad_norm",
    "dp_learning_rate", "dp_rounds", "dp_local_epochs",
)
MODULES = {
    "standard": ("app.federated.server", "app.federated.run_client"),
    "dp": ("app.federated.dp_server", "app.federated.dp_run_client"),
}


def _docker(*args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def docker_status() -> dict:
    """Is Docker usable, and is the image built?"""
    settings = get_settings()
    if shutil.which("docker") is None:
        return {"available": False, "image": False, "detail": "Docker is not installed."}
    try:
        info = _docker("info", "--format", "{{.ServerVersion}}", timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "image": False, "detail": "Docker did not respond."}
    if info.returncode != 0:
        return {"available": False, "image": False,
                "detail": "Docker is not running. Start Docker Desktop."}
    image = _docker("image", "inspect", settings.docker_image).returncode == 0
    return {"available": True, "image": image, "version": info.stdout.strip(),
            "detail": None if image else f"Image {settings.docker_image} is not built yet."}


def build_command() -> list[str]:
    return ["docker", "build", "-t", get_settings().docker_image, "-f", str(DOCKERFILE), str(BACKEND_ROOT)]


def gpu_works() -> bool:
    """Can containers use the NVIDIA GPU? (Docker Desktop + WSL2 GPU support)"""
    try:
        result = _docker(
            "run", "--rm", "--gpus", "all", get_settings().docker_image,
            "python", "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)",
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _mount(host: Path, container: str, read_only: bool = False) -> str:
    return f"{Path(host).resolve().as_posix()}:{container}{':ro' if read_only else ''}"


def compose_spec(
    network: dict,
    run_dir: Path,
    mode: str = "standard",
    checkpoint_name: str = "federated_densenet121.pth",
    gpu: bool = True,
    simulation_dir: Path | None = None,
) -> dict:
    settings = get_settings()
    simulation_dir = Path(simulation_dir or settings.simulation_dir)
    server_module, client_module = MODULES[mode]
    port = settings.server_port if mode == "standard" else settings.dp_server_port
    common_env = {f"FBCA_{key.upper()}": str(value) for key, value in settings.model_dump().items()
                  if key in FORWARDED_SETTINGS}
    common_env.update({
        "FBCA_NUM_HOSPITALS": str(network["num_hospitals"]),
        "FBCA_SERVER_PORT": str(settings.server_port),
        "FBCA_DP_SERVER_PORT": str(settings.dp_server_port),
        "PYTHONUNBUFFERED": "1",
    })

    def service(command: list[str], environment: dict, volumes: list[str]) -> dict:
        spec = {
            "image": settings.docker_image,
            "command": command,
            "environment": {**common_env, **environment},
            "volumes": volumes,
            "networks": ["federation"],
            "shm_size": "2gb",
            "restart": "no",
        }
        if gpu:
            spec["deploy"] = {"resources": {"reservations": {"devices": [
                {"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}
            ]}}}
        return spec

    services = {
        "coordinator": {
            **service(
                ["python", "-m", server_module, "--partition", network["partition"],
                 "--validation-dir", "/data", "--checkpoint", f"/run/checkpoints/{checkpoint_name}"],
                {"FBCA_SERVER_BIND_HOST": "0.0.0.0", "FBCA_TRAINING_RUN_DIR": "/run",
                 "FBCA_ARTIFACTS_DIR": "/run/artifacts", "TORCH_HOME": "/cache/torch"},
                [_mount(simulation_dir / SERVER_FOLDER, "/data", read_only=True),
                 _mount(run_dir, "/run"), "torch-cache:/cache/torch"],
            ),
            "ports": [f"127.0.0.1:{port}:{port}"],
            "healthcheck": {
                "test": ["CMD", "python", "-c",
                         f"import socket; socket.create_connection(('127.0.0.1', {port}), 2)"],
                "interval": "3s", "timeout": "3s", "retries": 200, "start_period": "10s",
            },
        }
    }
    for hospital in network["hospitals"]:
        services[hospital["folder"]] = {
            **service(
                ["python", "-m", client_module, "--data-dir", "/data"],
                {"FBCA_SERVER_HOST": "coordinator"},
                [_mount(simulation_dir / hospital["folder"], "/data", read_only=True)],
            ),
            "depends_on": {"coordinator": {"condition": "service_healthy"}},
            "labels": {"fbca.hospital": hospital["name"]},
        }

    return {
        "name": settings.docker_project,
        "services": services,
        "networks": {"federation": {"driver": "bridge"}},
        "volumes": {"torch-cache": {"name": "fbca-torch-cache"}},
    }


def to_yaml(value, indent: int = 0) -> str:
    """Minimal YAML writer (dicts, lists, scalars); strings are JSON-quoted."""
    pad = "  " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{key}:\n{to_yaml(item, indent + 1)}")
            else:
                lines.append(f"{pad}{key}: {_scalar(item)}")
        return "\n".join(lines)
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, dict) and item:
                body = to_yaml(item, indent + 1).lstrip()
                lines.append(f"{pad}- {body}")
            else:
                lines.append(f"{pad}- {_scalar(item)}")
        return "\n".join(lines)
    return pad + _scalar(value)


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        return "{}"
    if isinstance(value, list):
        return "[]"
    return json.dumps(str(value))


def write_compose(path: Path, spec: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by app.simulation.docker - one container per simulated hospital.\n"
    path.write_text(header + to_yaml(spec) + "\n", encoding="utf-8")
    return path


def compose_command(compose_file: Path, *args: str) -> list[str]:
    return ["docker", "compose", "-p", get_settings().docker_project, "-f", str(compose_file), *args]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="Build the federated image.")
    compose = sub.add_parser("compose", help="Write a compose file for the current network.")
    compose.add_argument("--run-dir", type=Path, required=True)
    compose.add_argument("--mode", choices=tuple(MODULES), default="standard")
    compose.add_argument("--cpu", action="store_true", help="Do not request the GPU.")
    args = parser.parse_args()

    if args.command == "build":
        raise SystemExit(subprocess.call(build_command()))
    network = load_network()
    if network is None:
        raise SystemExit("No simulated network. Run: python -m app.simulation.network")
    path = write_compose(args.run_dir / "docker-compose.yml",
                         compose_spec(network, args.run_dir, args.mode, gpu=not args.cpu))
    print(f"Wrote {path}\nStart it with: {' '.join(compose_command(path, 'up'))}")


if __name__ == "__main__":
    main()
