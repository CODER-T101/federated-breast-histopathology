import subprocess
import sys
import time

processes = []

try:
    for hospital_id in (1, 2, 3):
        print(f"Starting Hospital {hospital_id}...")

        process = subprocess.Popen([
            sys.executable,
            "-m",
            "app.federated.dp_run_client",
            "--hospital-id",
            str(hospital_id),
        ])

        processes.append(process)
        time.sleep(2)

    print("\nAll 3 hospital clients launched.")

    for process in processes:
        process.wait()

except KeyboardInterrupt:
    print("\nStopping all hospital clients...")
    for process in processes:
        process.terminate()

    for process in processes:
        process.wait()

finally:
    print("Client launcher finished.")