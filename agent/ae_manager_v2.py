"""BrightFizz V2 AE Manager — Hanz's GA-trained agent (V2 pipeline).

Loads the V2 GA-evolved TorchScript model. V2 uses direction one-hot
encoding (4 dims) instead of scalar (1 dim), giving 1764-dim input.

Requires: model.pt at /workspace/model.pt inside the container.
"""

import os
import numpy as np


class AEManager:
    """BrightFizz V2 agent — direction one-hot, mutation-only trained."""

    def __init__(self):
        model_path = os.environ.get("AE_MODEL_PATH", "/workspace/model.pt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"[brightfizz-v2] model.pt not found at {model_path}. "
                "Did you copy it into ae/src/ before building the container?"
            )

        import torch
        self.model = torch.jit.load(model_path, map_location="cpu")
        self.model.eval()
        self.prev_vcs = [np.zeros((7, 5, 25), dtype=np.float32) for _ in range(1)]
        self.frame_stack = 2
        print(f"[brightfizz-v2] ✅ Loaded model.pt from {model_path}")

    def ae(self, observation: dict) -> int:
        if observation.get("step", 0) == 0:
            self.prev_vcs = [np.zeros((7, 5, 25), dtype=np.float32) for _ in range(self.frame_stack - 1)]
        return self._model_inference(observation)

    def _model_inference(self, observation: dict) -> int:
        """V2 inference — direction one-hot, 1764-dim input."""
        import torch

        def _safe(v, default=0.0):
            if v is None:
                return float(default)
            if isinstance(v, (int, float, np.floating, np.integer)):
                return float(v)
            if hasattr(v, '__len__') and hasattr(v, '__getitem__'):
                try:
                    return float(v[0]) if len(v) > 0 else float(default)
                except (IndexError, TypeError):
                    return float(default)
            return float(v)

        def _arr(*values):
            out = []
            for v in values:
                a = np.asarray(v, dtype=np.float32)
                if a.ndim == 0:
                    a = a.reshape(1)
                out.append(a.ravel())
            return np.concatenate(out).astype(np.float32)

        def _dir_onehot(direction):
            d = int(_safe(direction, 0)) % 4
            return np.array([1.0 if i == d else 0.0 for i in range(4)], dtype=np.float32)

        vc = np.asarray(observation.get("agent_viewcone", np.zeros((7, 5, 25))), dtype=np.float32)
        frames = [vc.ravel()]
        for pvc in self.prev_vcs:
            frames.append(np.asarray(pvc, dtype=np.float32).ravel())

        am = observation.get("action_mask", [1] * 6)
        loc = observation.get("location", [0, 0])

        # V2: direction one-hot (4 dims) instead of scalar (1 dim)
        scalars = _arr(
            _dir_onehot(observation.get("direction", 0)),
            _safe(loc[0] if hasattr(loc, '__getitem__') else loc, 0) / 16.0,
            _safe(loc[1] if hasattr(loc, '__getitem__') and len(loc) > 1 else 0, 0) / 16.0,
            _safe(observation.get("health"), 60.0) / 60.0,
            _safe(observation.get("team_bombs"), 0) / 10.0,
        )

        features = np.concatenate(frames + [scalars, _arr(*am)]).astype(np.float32)

        self.prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(self.prev_vcs) > self.frame_stack - 1:
            self.prev_vcs.pop(0)

        with torch.no_grad():
            tensor = torch.from_numpy(features).unsqueeze(0).float()
            q_values = self.model(tensor).squeeze(0).numpy()

        am_np = np.asarray(am, dtype=np.float32)
        return int(np.argmax(np.where(am_np > 0.5, q_values, -np.inf)))
