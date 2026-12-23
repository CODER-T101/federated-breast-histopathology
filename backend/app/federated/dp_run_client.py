"""Start one hospital's DP Flower client (same arguments as run_client)."""
import argparse

import flwr as fl

from app.config import get_settings
from app.federated.client_data import add_client_arguments, resolve_client_data
from app.federated.dp_client import DPHospitalClient


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    add_client_arguments(parser)
    args = parser.parse_args()

    data = resolve_client_data(args.data_dir, args.hospital_id, args.partition)
    client = DPHospitalClient(data)
    print(f"Connecting DP {data.name} (hospital {data.hospital_id}) to "
          f"{settings.dp_server_address}...", flush=True)
    fl.client.start_client(server_address=settings.dp_server_address, client=client.to_client())


if __name__ == "__main__":
    main()
