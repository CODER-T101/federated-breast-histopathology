"""Flower client wrapping one hospital's local training."""
from __future__ import annotations

import flwr as fl

from app.federated.client_data import ClientData
from app.federated.core import LocalTrainer
from app.ml.models import state_to_arrays


class HospitalClient(fl.client.NumPyClient):
    def __init__(self, client: ClientData):
        self.client = client
        self.trainer = LocalTrainer(client.hospital_id, client.data, client.partition)
        print(f"{client.name} | data: {client.source}", flush=True)
        print(self.trainer.describe(), flush=True)

    def get_parameters(self, config):
        return state_to_arrays(self.trainer.model)

    def fit(self, parameters, config):
        arrays, examples, metrics = self.trainer.fit(parameters, config)
        return arrays, examples, {**metrics, "hospital_name": self.client.name}
