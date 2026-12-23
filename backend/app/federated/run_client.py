"""Start one hospital's Flower client.

Simulated network (each hospital sees only its own folder):
    python -m app.federated.run_client --data-dir ../simulation/hospital_1

Legacy shared partitions:
    python -m app.federated.run_client --hospital-id 1 --partition iid
"""
import argparse

import flwr as fl

from app.config import get_settings
from app.federated.client import HospitalClient
from app.federated.client_data import add_client_arguments, resolve_client_data


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    add_client_arguments(parser)
    args = parser.parse_args()

    data = resolve_client_data(args.data_dir, args.hospital_id, args.partition)
    client = HospitalClient(data)
    print(f"Connecting {data.name} (hospital {data.hospital_id}, {data.partition}) "
          f"to {settings.server_address}...", flush=True)
    fl.client.start_client(server_address=settings.server_address, client=client.to_client())


if __name__ == "__main__":
    main()
