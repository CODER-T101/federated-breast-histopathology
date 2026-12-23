"""Launch and supervise a federated run of the simulated hospital network.

Every run first makes sure the simulated network (``app.simulation.network``)
matches the requested hospital count and partition, rebuilding it if needed.
Each hospital then trains only on its own folder, with one of two runtimes:

* ``process`` - one local process per hospital, started with
  ``--data-dir simulation/hospital_<i>``. Quick, no Docker needed.
* ``docker``  - one container per hospital (``app.simulation.docker``); each
  container mounts only its own folder, read-only, and the containers talk
  over a private Docker network. This is the stronger isolation.

The coordinator writes progress.json / round_history.json into the run
directory, which ``get_status`` reads for the dashboard.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings, normalize_partition
from app.ml.checkpoints import write_json
from app.ml.serving import set_serving_checkpoint
from app.simulation import docker as sim_docker
from app.simulation.network import MAX_HOSPITALS, SERVER_FOLDER, ensure_network, load_network

BACKEND_ROOT = Path(__file__).resolve().parents[2]
RUNTIMES = ("process", "docker")

MODES = {
    "standard": {
        "server": "app.federated.server",
        "client": "app.federated.run_client",
        "checkpoint": "federated_densenet121_{partition}.pth",
    },
    "dp": {
        "server": "app.federated.dp_server",
        "client": "app.federated.dp_run_client",
        "checkpoint": "dp_federated_densenet121_{partition}.pth",
    },
}

_lock = threading.RLock()
_processes: dict[str, subprocess.Popen] = {}


def _initial_state() -> dict:
    settings = get_settings()
    return {
        "status": "idle",
        "phase": "idle",
        "mode": "standard",
        "runtime": "process",
        "current_round": 0,
        "total_rounds": settings.num_rounds,
        "hospitals": settings.num_hospitals,
        "started_at": None,
        "finished_at": None,
        "error": None,
        "warnings": [],
        "run_id": None,
        "logs_directory": None,
        "partition": "iid",
        "network": None,
    }


_state = _initial_state()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_status() -> None:
    write_json(get_settings().training_dir / "live_status.json", _state)


def _set(**values) -> None:
    with _lock:
        _state.update(values)
        _save_status()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def _network_summary(network: dict | None) -> dict | None:
    if not network:
        return None
    return {
        "partition": network["partition"],
        "num_hospitals": network["num_hospitals"],
        "storage": network.get("storage"),
        "created_at": network.get("created_at"),
        "hospitals": network["hospitals"],
        "server": network["server"],
    }


def get_status() -> dict:
    with _lock:
        result = dict(_state)

    directory = result.get("logs_directory")
    if directory:
        progress = _read_json(Path(directory) / "progress.json") or {}
        if "privacy" in progress:
            result["privacy"] = progress["privacy"]
        for key in ("phase", "current_round", "total_rounds", "latest_metrics", "partition"):
            # The manager's own phases (building, waiting) win until the
            # coordinator has started reporting.
            if key in progress and result["status"] in ("running", "completed"):
                result[key] = progress[key]
        history = _read_json(Path(directory) / "round_history.json")
        result["round_history"] = history if isinstance(history, list) else []
    return result


def get_network() -> dict:
    """The current simulated network and whether Docker can run it."""
    return {
        "network": _network_summary(load_network()),
        "docker": sim_docker.docker_status(),
        "max_hospitals": MAX_HOSPITALS,
        "runtimes": list(RUNTIMES),
    }


def latest_dp_run() -> dict | None:
    """Summary of the most recent differentially private run, if any."""
    runs_root = get_settings().training_dir / "logs"
    if not runs_root.is_dir():
        return None
    for log_dir in sorted(runs_root.glob("run_*"), reverse=True):
        meta = _read_json(log_dir / "run.json") or {}
        if meta.get("mode") != "dp":
            continue
        history = _read_json(log_dir / "round_history.json")
        progress = _read_json(log_dir / "progress.json") or {}
        if not isinstance(history, list) or len(history) < 2:
            continue
        trained = [r for r in history if r.get("round", 0) > 0]
        last = trained[-1]
        best = next((r for r in reversed(trained) if r.get("is_best")), last)
        plan = progress.get("privacy") or {}
        return {
            "run_id": log_dir.name.removeprefix("run_"),
            "finished_at": progress.get("updated_at"),
            "completed": len(trained) >= int(progress.get("total_rounds") or 0),
            "rounds": len(trained),
            "planned_rounds": progress.get("total_rounds"),
            "hospitals": [h["name"] for h in (meta.get("network") or {}).get("hospitals", [])],
            "runtime": meta.get("runtime"),
            "epsilon_spent": last.get("max_epsilon"),
            "target_epsilon": plan.get("target_epsilon"),
            "delta": plan.get("delta"),
            "noise_multiplier": plan.get("noise_multiplier"),
            "best_round": best.get("round"),
            "validation_auc": best.get("roc_auc"),
            "validation_accuracy": best.get("accuracy"),
            "validation_sensitivity": best.get("sensitivity"),
            "validation_specificity": best.get("specificity"),
        }
    return None


def _restore_latest_run() -> None:
    """Show the latest saved run after an API restart, without relaunching it."""
    settings = get_settings()
    runs_root = settings.training_dir / "logs"
    if not runs_root.is_dir():
        return

    for log_dir in sorted(runs_root.glob("run_*"), reverse=True):
        progress = _read_json(log_dir / "progress.json")
        if not isinstance(progress, dict):
            continue
        history = _read_json(log_dir / "round_history.json")
        meta = _read_json(log_dir / "run.json") or {}
        current_round = int(progress.get("current_round", 0))
        total_rounds = int(progress.get("total_rounds", settings.num_rounds))
        phase = progress.get("phase", "unknown")
        completed = current_round >= total_rounds and phase in ("round_completed", "completed")

        with _lock:
            _state.update({
                "status": "completed" if completed else "stopped",
                "phase": phase if completed else "interrupted_after_restart",
                "current_round": current_round,
                "total_rounds": total_rounds,
                "hospitals": int(progress.get("hospitals", settings.num_hospitals)),
                "finished_at": progress.get("updated_at"),
                "run_id": log_dir.name.removeprefix("run_"),
                "partition": progress.get("partition", "iid"),
                "mode": meta.get("mode", "standard"),
                "runtime": meta.get("runtime", "process"),
                "network": meta.get("network"),
                "logs_directory": str(log_dir),
                "latest_metrics": progress.get("latest_metrics"),
                "round_history": history if isinstance(history, list) else [],
            })
            _save_status()
        return


def _port_ready(port: int, timeout: float = 180) -> bool:
    settings = get_settings()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _lock:
            server = _processes.get("coordinator")
        if server is not None and server.poll() is not None:
            return False
        try:
            with socket.create_connection((settings.server_host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _terminate(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=10)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _stop_processes() -> None:
    with _lock:
        processes = list(_processes.values())
    for process in reversed(processes):
        _terminate(process)


def _popen(command: list[str], log_file, env: dict | None = None) -> subprocess.Popen:
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(
        command,
        cwd=str(BACKEND_ROOT),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        **kwargs,
    )


def start_training(
    partition: str = "iid",
    mode: str = "standard",
    hospitals: int | None = None,
    runtime: str = "process",
    names: list[str] | None = None,
    warnings: list[str] | None = None,
) -> dict:
    settings = get_settings()
    partition = normalize_partition(partition)
    hospitals = int(hospitals or settings.num_hospitals)
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}.")
    if runtime not in RUNTIMES:
        raise ValueError(f"Unknown runtime {runtime!r}; expected one of {RUNTIMES}.")
    if not 2 <= hospitals <= MAX_HOSPITALS:
        raise ValueError(f"Choose between 2 and {MAX_HOSPITALS} hospitals.")
    port = settings.server_port if mode == "standard" else settings.dp_server_port

    with _lock:
        if _state["status"] in ("starting", "running", "stopping"):
            raise RuntimeError("Federated training is already active.")
        try:
            with socket.create_connection((settings.server_host, port), timeout=0.5):
                raise RuntimeError(f"Port {port} is already in use. Stop the existing Flower server first.")
        except OSError:
            pass

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = settings.training_dir / "logs" / f"run_{run_id}"
        log_dir.mkdir(parents=True, exist_ok=True)
        _processes.clear()
        _state.clear()
        _state.update(_initial_state())
        _state.update({
            "status": "starting",
            "phase": "preparing_network",
            "mode": mode,
            "runtime": runtime,
            "partition": partition,
            "hospitals": hospitals,
            "warnings": list(warnings or []),
            "total_rounds": settings.num_rounds if mode == "standard" else settings.dp_rounds,
            "started_at": _now(),
            "run_id": run_id,
            "logs_directory": str(log_dir),
        })
        _save_status()

        threading.Thread(
            target=_run_training,
            args=(log_dir, partition, mode, port, hospitals, runtime, names),
            daemon=True,
        ).start()
        return dict(_state)


def _stopping() -> bool:
    with _lock:
        return _state["status"] == "stopping"


def _run_training(log_dir: Path, partition: str, mode: str, port: int,
                  hospitals: int, runtime: str, names: list[str] | None) -> None:
    spec = MODES[mode]
    checkpoint = log_dir / "checkpoints" / spec["checkpoint"].format(partition=partition)
    try:
        network, _ = ensure_network(hospitals, partition, names)
        summary = _network_summary(network)
        write_json(log_dir / "run.json", {"mode": mode, "runtime": runtime, "partition": partition,
                                          "network": summary})
        _set(network=summary)
        if _stopping():
            raise InterruptedError

        if runtime == "docker":
            _run_docker(log_dir, network, mode, checkpoint)
        else:
            _run_processes(log_dir, network, mode, port, checkpoint)

        if mode == "standard" and checkpoint.is_file():
            set_serving_checkpoint(checkpoint, run_id=log_dir.name, partition=partition,
                                   hospitals=hospitals, runtime=runtime)
        _set(status="completed", phase="completed", finished_at=_now(), checkpoint=str(checkpoint),
             current_round=_state["total_rounds"])

    except InterruptedError:
        _shutdown(runtime, log_dir)
        _set(status="stopped", phase="stopped", finished_at=_now())
    except Exception as exc:
        _shutdown(runtime, log_dir)
        if _stopping():
            _set(status="stopped", phase="stopped", finished_at=_now())
        else:
            _set(status="failed", phase="failed", error=str(exc), finished_at=_now())


def _shutdown(runtime: str, log_dir: Path) -> None:
    if runtime == "docker":
        compose_file = log_dir / "docker-compose.yml"
        if compose_file.is_file():
            subprocess.run(sim_docker.compose_command(compose_file, "down", "--timeout", "5"),
                           capture_output=True, timeout=120)
    _stop_processes()


# ----------------------------------------------------------------- processes

def _run_processes(log_dir: Path, network: dict, mode: str, port: int, checkpoint: Path) -> None:
    settings = get_settings()
    spec = MODES[mode]
    simulation = settings.simulation_dir
    base_env = os.environ.copy()
    base_env.update({"FBCA_NUM_HOSPITALS": str(network["num_hospitals"]), "PYTHONUNBUFFERED": "1"})
    python = [sys.executable, "-m"]

    with ExitStack() as files:
        def log(name: str):
            return files.enter_context((log_dir / f"{name}.log").open("w", encoding="utf-8", errors="replace"))

        server_env = {**base_env, "FBCA_TRAINING_RUN_DIR": str(log_dir)}
        server = _popen(
            python + [spec["server"], "--partition", network["partition"],
                      "--validation-dir", str(simulation / SERVER_FOLDER), "--checkpoint", str(checkpoint)],
            log("coordinator"), server_env,
        )
        with _lock:
            _processes["coordinator"] = server
        _set(phase="waiting_for_server")

        if not _port_ready(port):
            raise RuntimeError("The coordinator did not become ready. Check coordinator.log.")
        if _stopping():
            raise InterruptedError
        _set(status="running", phase="starting_hospitals")

        clients = []
        for hospital in network["hospitals"]:
            folder = simulation / hospital["folder"]
            # The hospital's settings point only at its own folder, so it
            # cannot find the shared dataset even through configuration.
            env = {**base_env, "FBCA_PROCESSED_DIR": str(folder), "FBCA_RAW_DATASET_ROOT": str(folder)}
            process = _popen(python + [spec["client"], "--data-dir", str(folder)], log(hospital["folder"]), env)
            clients.append((hospital, process))
            with _lock:
                _processes[hospital["folder"]] = process
        _set(phase="training")

        while server.poll() is None:
            if _stopping():
                raise InterruptedError
            for hospital, process in clients:
                code = process.poll()
                if code not in (None, 0):
                    raise RuntimeError(f"{hospital['name']} exited with code {code}. Check its log.")
            time.sleep(1)

        if server.returncode != 0:
            raise RuntimeError(f"The coordinator exited with code {server.returncode}.")
        for hospital, process in clients:
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _terminate(process)
                code = process.poll()
            if code != 0:
                raise RuntimeError(f"{hospital['name']} exited with code {code}.")


# -------------------------------------------------------------------- docker

def _compose_states(compose_file: Path) -> dict[str, dict]:
    result = subprocess.run(sim_docker.compose_command(compose_file, "ps", "-a", "--format", "json"),
                            capture_output=True, text=True, timeout=30)
    text = result.stdout.strip()
    if not text:
        return {}
    try:
        items = json.loads(text)
        items = items if isinstance(items, list) else [items]
    except json.JSONDecodeError:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {item["Service"]: item for item in items}


def _run_docker(log_dir: Path, network: dict, mode: str, checkpoint: Path) -> None:
    settings = get_settings()
    status = sim_docker.docker_status()
    if not status["available"]:
        raise RuntimeError(status["detail"])

    with ExitStack() as files:
        def log(name: str):
            return files.enter_context((log_dir / f"{name}.log").open("w", encoding="utf-8", errors="replace"))

        if not status["image"]:
            _set(phase="building_image")
            build = _popen(sim_docker.build_command(), log("docker_build"))
            with _lock:
                _processes["docker_build"] = build
            while build.poll() is None:
                if _stopping():
                    raise InterruptedError
                time.sleep(2)
            if build.returncode != 0:
                raise RuntimeError("Building the Docker image failed. Check docker_build.log.")

        gpu = settings.docker_gpu
        if gpu:
            _set(phase="checking_gpu")
            gpu = sim_docker.gpu_works()
            if not gpu:
                with _lock:
                    _state["warnings"] = _state["warnings"] + [
                        "Containers cannot use the GPU, so they train on the CPU. This is much slower."
                    ]

        compose_file = sim_docker.write_compose(
            log_dir / "docker-compose.yml",
            sim_docker.compose_spec(network, log_dir, mode, checkpoint.name, gpu=gpu),
        )
        _set(phase="starting_containers")
        up = subprocess.run(sim_docker.compose_command(compose_file, "up", "-d"),
                            capture_output=True, text=True, timeout=900)
        (log_dir / "compose.log").write_text(up.stdout + up.stderr, encoding="utf-8")
        if up.returncode != 0:
            raise RuntimeError("docker compose up failed. Check compose.log.")
        if _stopping():
            raise InterruptedError
        _set(status="running", phase="training")

        services = ["coordinator"] + [h["folder"] for h in network["hospitals"]]
        for service in services:
            follower = _popen(
                sim_docker.compose_command(compose_file, "logs", "--follow", "--no-log-prefix", service),
                log(service),
            )
            with _lock:
                _processes[f"logs_{service}"] = follower

        names = {h["folder"]: h["name"] for h in network["hospitals"]}
        while True:
            if _stopping():
                raise InterruptedError
            states = _compose_states(compose_file)
            coordinator = states.get("coordinator", {})
            for service, name in names.items():
                state = states.get(service, {})
                if state.get("State") == "exited" and int(state.get("ExitCode", 0)) != 0:
                    raise RuntimeError(f"{name}'s container exited with code {state['ExitCode']}. "
                                       f"Check {service}.log.")
            if coordinator.get("State") == "exited":
                if int(coordinator.get("ExitCode", 0)) != 0:
                    raise RuntimeError("The coordinator container failed. Check coordinator.log.")
                break
            time.sleep(3)

        # Let the hospitals disconnect cleanly, then remove the containers.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            states = _compose_states(compose_file)
            if all(states.get(s, {}).get("State") == "exited" for s in names):
                break
            time.sleep(2)
        states = _compose_states(compose_file)
        for service, name in names.items():
            code = int(states.get(service, {}).get("ExitCode", 0))
            if code != 0:
                raise RuntimeError(f"{name}'s container exited with code {code}.")
        time.sleep(2)  # let the log followers flush
        subprocess.run(sim_docker.compose_command(compose_file, "down"), capture_output=True, timeout=120)
        _stop_processes()


def stop_training() -> dict:
    with _lock:
        if _state["status"] not in ("starting", "running", "stopping"):
            return dict(_state)
        _state.update({"status": "stopping", "phase": "stopping"})
        _save_status()
    _stop_processes()
    return get_status()


def get_logs(lines: int = 200) -> dict:
    with _lock:
        directory = _state.get("logs_directory")
    if not directory:
        return {"logs": {}, "message": "No training run has been started."}

    result = {}
    for path in sorted(Path(directory).glob("*.log")):
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            result[path.name] = "\n".join(content.splitlines()[-lines:])
        except OSError as exc:
            result[path.name] = f"Unable to read log: {exc}"
    return {"logs": result, "message": None}


_restore_latest_run()
