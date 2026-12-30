"""Plays a trained network in the competition container.

Needs only NumPy, PyTorch and the model exported by either trainer in ga/. The model
is read from /workspace/model.pt, or from the path in AE_MODEL_PATH.
"""

import os

import numpy as np
import torch

VIEW = (7, 5, 25)
ONE_HOT_INPUTS = 1764  # train_ga_v2.py gives the direction as four inputs, train_ga.py as one


class AEManager:
    def __init__(self):
        path = os.environ.get("AE_MODEL_PATH", "/workspace/model.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no model at {path}: copy model.pt into the container before building it")
        self.model = torch.jit.load(path, map_location="cpu").eval()
        self.one_hot = next(self.model.parameters()).shape[1] == ONE_HOT_INPUTS
        self.last_view = np.zeros(VIEW, np.float32)

    def ae(self, observation: dict) -> int:
        """Choose one of the six actions."""
        if observation["step"] == 0:  # a new round
            self.last_view = np.zeros(VIEW, np.float32)
        features = self.flatten(observation)
        self.last_view = np.asarray(observation["agent_viewcone"], np.float32)
        with torch.no_grad():
            scores = self.model(torch.from_numpy(features)[None])[0].numpy()
        legal = np.asarray(observation["action_mask"]) > 0
        return int(np.argmax(np.where(legal, scores, -np.inf)))

    def flatten(self, obs):
        """The same inputs, in the same order, as flatten() in ga/network.py."""
        facing = int(obs["direction"])
        return np.concatenate([
            np.ravel(obs["agent_viewcone"]),
            np.ravel(self.last_view),
            np.eye(4)[facing] if self.one_hot else [facing / 4],
            np.asarray(obs["location"][:2]) / 16,
            [float(np.ravel(obs["health"])[0]) / 60, float(np.ravel(obs["team_bombs"])[0]) / 10],
            obs["action_mask"],
        ]).astype(np.float32)
