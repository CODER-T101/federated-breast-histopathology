
import argparse

import flwr as fl

from app.federated.dp_client import DPHospitalClient


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--hospital-id",
        type=int,
        required=True,
        choices=[1, 2, 3],
    )

    args = parser.parse_args()

    client = DPHospitalClient(args.hospital_id)

    server_address = "127.0.0.1:8081"

    print(
        f"Connecting DP Hospital {args.hospital_id} "
        f"to server at {server_address}..."
    )

    fl.client.start_client(
        server_address=server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
