"""The network that both trainers evolve, and what it sees.

It sees the current and the previous view, plus its position, health, bombs and
legal actions. Version 1 gives the facing direction as one number and version 2 as
four on/off inputs, so the input size (1,761 or 1,764) tells the two apart.
"""

from __future__ import annotations

import numpy as np

VIEW = (7, 5, 25)
ACTIONS = 6
HIDDEN = (256, 128, 64)


def input_size(one_hot):
    return 2 * int(np.prod(VIEW)) + (4 if one_hot else 1) + 4 + ACTIONS


def flatten(obs, last_view, one_hot):
    """One observation as a flat list of numbers, scaled to roughly 0 to 1."""
    facing = int(obs["direction"])
    return np.concatenate([
        np.ravel(obs["agent_viewcone"]),
        np.ravel(last_view),
        np.eye(4)[facing] if one_hot else [facing / 4],
        np.asarray(obs["location"][:2]) / 16,
        [float(np.ravel(obs["health"])[0]) / 60, float(np.ravel(obs["team_bombs"])[0]) / 10],
        obs["action_mask"],
    ]).astype(np.float32)


class MLPPolicy:
    """A small feed-forward network. All its weights are in one flat array, `theta`."""

    def __init__(self, input_dim, hidden_sizes=HIDDEN, theta=None):
        self.hidden_sizes = [int(h) for h in hidden_sizes]
        sizes = [input_dim, *self.hidden_sizes, ACTIONS]
        self.shapes = list(zip(sizes[1:], sizes))
        self.total_weights = sum(out * into + out for out, into in self.shapes)
        if theta is None:
            theta = np.random.randn(self.total_weights).astype(np.float32) * 0.1
        self.theta = theta

    def layers(self):
        """The weights and biases of each layer, as views into theta."""
        i = 0
        for out, into in self.shapes:
            weights = self.theta[i:i + out * into].reshape(out, into)
            i += out * into
            yield weights, self.theta[i:i + out]
            i += out

    def forward(self, x):
        *hidden, (weights, bias) = self.layers()
        for w, b in hidden:
            x = np.maximum(0, x @ w.T + b)
        return x @ weights.T + bias


class Player:
    """Plays a network in one seat of a game and remembers its last view."""

    def __init__(self, forward, one_hot):
        self.forward, self.one_hot = forward, one_hot
        self.last_view = np.zeros(VIEW, np.float32)

    def act(self, obs):
        if obs["step"] == 0:
            self.last_view = np.zeros(VIEW, np.float32)
        scores = self.forward(flatten(obs, self.last_view, self.one_hot))
        self.last_view = np.asarray(obs["agent_viewcone"], np.float32)
        return int(np.argmax(np.where(np.asarray(obs["action_mask"]) > 0, scores, -np.inf)))


def load_player(path):
    """Load a trained network, either an exported .pt model or an .npz checkpoint."""
    if str(path).endswith(".npz"):
        with np.load(path) as saved:
            theta = saved["best_theta"] if "best_theta" in saved else saved["theta"]
            size = int(saved["input_dim"])
            forward = MLPPolicy(size, saved["hidden_sizes"], theta).forward
    else:
        import torch

        model = torch.jit.load(path, map_location="cpu").eval()
        size = next(model.parameters()).shape[1]

        def forward(x):
            with torch.no_grad():
                return model(torch.from_numpy(x)[None])[0].numpy()

    return Player(forward, one_hot=size == input_size(True))


def export_torchscript(policy, path):
    """Save the network for the competition container. Training goes on if this fails."""
    try:
        import torch
        from torch import nn

        layers = []
        for weights, bias in policy.layers():
            linear = nn.Linear(weights.shape[1], weights.shape[0])
            linear.weight.data = torch.from_numpy(weights.copy())
            linear.bias.data = torch.from_numpy(bias.copy())
            layers += [linear, nn.ReLU()]
        model = nn.Sequential(*layers[:-1]).eval()
        torch.jit.trace(model, torch.zeros(1, policy.shapes[0][1])).save(path)
    except Exception as error:
        print(f"  could not export {path}: {error}")
