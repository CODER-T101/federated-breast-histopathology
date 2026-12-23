
import argparse

import flwr as fl

from app.federated.client import HospitalClient


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--hospital-id",
        type=int,
        required=True,
        choices=[1, 2, 3],
    )

    parser.add_argument(
        "--partition",
        type=str,
        choices=["iid", "non_iid"],
        default="iid",
    )

    args = parser.parse_args()

    client = HospitalClient(
        hospital_id=args.hospital_id,
        partition=args.partition,
    )

    print(
        f"Connecting Hospital {args.hospital_id} "
        f"using {args.partition} partition "
        "to federated server at 127.0.0.1:8080..."
    )

    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
