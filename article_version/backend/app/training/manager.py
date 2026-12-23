import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "backend"
TRAINING_DIR = PROJECT_ROOT / "artifacts" / "training"

SERVER_ADDRESS = ("127.0.0.1", 8080)
NUM_HOSPITALS = 3
NUM_ROUNDS = 5

_lock = threading.RLock()
_processes = {}
_state = {
    "status": "idle",
    "phase": "idle",
    "current_round": 0,
    "total_rounds": NUM_ROUNDS,
    "hospitals": NUM_HOSPITALS,
    "started_at": None,
    "finished_at": None,
    "error": None,
    "run_id": None,
    "logs_directory": None,
    "partition": "iid",
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _save_status():
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    target = TRAINING_DIR / "live_status.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(_state, indent=2), encoding="utf-8")
    temporary.replace(target)


def get_status():
    with _lock:
        result = dict(_state)

    directory = result.get("logs_directory")
    if directory:
        progress_path = Path(directory) / "progress.json"
        history_path = Path(directory) / "round_history.json"

        try:
            if progress_path.is_file():
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
                for key in ("phase","current_round","total_rounds","latest_metrics","partition",):
                    if key in progress:
                        result[key] = progress[key]
        except (OSError, json.JSONDecodeError):
            pass

        try:
            if history_path.is_file():
                result["round_history"] = json.loads(
                    history_path.read_text(encoding="utf-8")
                )
        except (OSError, json.JSONDecodeError):
            result["round_history"] = []

    return result



def _restore_latest_run():
    """Restore the latest saved training run without launching processes."""
    runs_root = TRAINING_DIR / "logs"

    if not runs_root.is_dir():
        return

    for log_dir in sorted(runs_root.glob("run_*"), reverse=True):
        progress_path = log_dir / "progress.json"
        history_path = log_dir / "round_history.json"

        if not progress_path.is_file():
            continue

        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = []
        except (OSError, json.JSONDecodeError):
            history = []

        current_round = int(progress.get("current_round", 0))
        total_rounds = int(progress.get("total_rounds", NUM_ROUNDS))
        saved_phase = progress.get("phase", "unknown")

        completed = (
            current_round >= total_rounds
            and saved_phase in ("round_completed", "completed")
        )

        with _lock:
            _state.update({
                "status": "completed" if completed else "stopped",
                "phase": saved_phase if completed else "interrupted_after_restart",
                "current_round": current_round,
                "total_rounds": total_rounds,
                "hospitals": int(progress.get("hospitals", NUM_HOSPITALS)),
                "started_at": None,
                "finished_at": progress.get("updated_at"),
                "error": None,
                "run_id": log_dir.name.removeprefix("run_"),
                "partition": progress.get("partition", "iid"),
                "logs_directory": str(log_dir),
                "latest_metrics": progress.get("latest_metrics"),
                "round_history": history,
            })
            _save_status()

        print(
            f"[Training recovery] Restored {log_dir.name}: "
            f"{_state['status']}, round {current_round}/{total_rounds}"
        )
        return


def _port_ready(timeout=90):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        with _lock:
            server = _processes.get("server")

        if server is not None and server.poll() is not None:
            return False

        try:
            with socket.create_connection(SERVER_ADDRESS, timeout=1):
                return True
        except OSError:
            time.sleep(0.5)

    return False


def _terminate(process):
    if process is None or process.poll() is not None:
        return

    try:
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _stop_processes():
    with _lock:
        processes = list(_processes.values())

    for process in reversed(processes):
        _terminate(process)


def start_training(partition="iid"):
    if partition not in ("iid", "non_iid"):
        raise ValueError(
            "Partition must be either 'iid' or 'non_iid'."
        )

    with _lock:
        if _state["status"] in ("starting", "running", "stopping"):
            raise RuntimeError("Federated training is already active.")

        server_file = BACKEND_ROOT / "app" / "federated" / "server.py"
        client_file = BACKEND_ROOT / "app" / "federated" / "run_client.py"

        if not server_file.is_file():
            raise RuntimeError(f"Flower server not found: {server_file}")

        if not client_file.is_file():
            raise RuntimeError(f"Flower client runner not found: {client_file}")

        try:
            with socket.create_connection(SERVER_ADDRESS, timeout=0.5):
                raise RuntimeError(
                    "Port 8080 is already in use. Stop the existing Flower server "
                    "before starting managed training."
                )
        except OSError:
            pass

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = TRAINING_DIR / "logs" / f"run_{run_id}"
        log_dir.mkdir(parents=True, exist_ok=True)

        _processes.clear()

        _state.update({
            "status": "starting",
            "partition": partition,
            "phase": "starting_server",
            "current_round": 0,
            "total_rounds": NUM_ROUNDS,
            "hospitals": NUM_HOSPITALS,
            "started_at": _now(),
            "finished_at": None,
            "error": None,
            "run_id": run_id,
            "logs_directory": str(log_dir),
        })
        _save_status()

        worker = threading.Thread(
            target=_run_training,
            args=(log_dir, partition),
            daemon=True,
        )
        worker.start()

        return dict(_state)


def _run_training(log_dir, partition="iid"):
    try:
        server_log = (log_dir / "server.log").open(
            "w", encoding="utf-8", errors="replace"
        )

        server_env = os.environ.copy()

        server_env["FBCA_TRAINING_RUN_DIR"] = str(log_dir)

        checkpoint_dir = log_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        server_env["FBCA_CHECKPOINT_PATH"] = str(
            checkpoint_dir /
            f"federated_densenet121_{partition}.pth"
        )

        server_env["FBCA_PARTITION"] = partition

        server = subprocess.Popen(
            [sys.executable, "-m", "app.federated.server"],
            cwd=str(BACKEND_ROOT),
            stdout=server_log,
            stderr=subprocess.STDOUT,
            env=server_env,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

        with _lock:
            _processes["server"] = server
            _state["phase"] = "waiting_for_server"
            _save_status()

        if not _port_ready():
            raise RuntimeError(
                "Flower server did not become ready. Check server.log."
            )

        with _lock:
            if _state["status"] == "stopping":
                raise InterruptedError("Training stopped by user.")

            _state["status"] = "running"
            _state["phase"] = "starting_clients"
            _save_status()

        clients = []

        for hospital_id in range(1, NUM_HOSPITALS + 1):
            log_file = (log_dir / f"hospital_{hospital_id}.log").open(
                "w", encoding="utf-8", errors="replace"
            )

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "app.federated.run_client",
                    "--hospital-id",
                    str(hospital_id),
                    "--partition",
                    partition,
                ],
                cwd=str(BACKEND_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )

            clients.append(process)

            with _lock:
                _processes[f"hospital_{hospital_id}"] = process

        with _lock:
            _state["phase"] = "training"
            _save_status()

        while server.poll() is None:
            with _lock:
                if _state["status"] == "stopping":
                    raise InterruptedError("Training stopped by user.")

            for hospital_id, client in enumerate(clients, start=1):
                code = client.poll()
                if code is not None and code != 0:
                    raise RuntimeError(
                        f"Hospital {hospital_id} exited with code {code}. "
                        "Check its log."
                    )

            time.sleep(1)

        server_code = server.wait()

        for hospital_id, client in enumerate(clients, start=1):
            try:
                client_code = client.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _terminate(client)
                client_code = client.poll()

            if client_code != 0:
                raise RuntimeError(
                    f"Hospital {hospital_id} exited with code {client_code}."
                )

        if server_code != 0:
            raise RuntimeError(f"Flower server exited with code {server_code}.")

        with _lock:
            _state["status"] = "completed"
            _state["phase"] = "completed"
            _state["current_round"] = NUM_ROUNDS
            _state["finished_at"] = _now()
            _save_status()

    except InterruptedError:
        _stop_processes()

        with _lock:
            _state["status"] = "stopped"
            _state["phase"] = "stopped"
            _state["finished_at"] = _now()
            _save_status()

    except Exception as exc:
        _stop_processes()

        with _lock:
            _state["status"] = "failed"
            _state["phase"] = "failed"
            _state["error"] = str(exc)
            _state["finished_at"] = _now()
            _save_status()


def stop_training():
    with _lock:
        if _state["status"] not in ("starting", "running", "stopping"):
            return dict(_state)

        _state["status"] = "stopping"
        _state["phase"] = "stopping"
        _save_status()

    _stop_processes()
    return get_status()


def get_logs(lines=200):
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
