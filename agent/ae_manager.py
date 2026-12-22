"""BrightFizz AE Manager — Hanz's GA-trained agent.

Loads the GA-evolved TorchScript model. No fallback — if model.pt
is missing or fails to load, the container will error so we know.

Requires: model.pt at /workspace/model.pt inside the container.
"""

import os

import numpy as np


class AEManager:
    """BrightFizz agent — GA-evolved neural network, no heuristic fallback."""

    def __init__(self):
        model_path = os.environ.get("AE_MODEL_PATH", "/workspace/model.pt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"[brightfizz] model.pt not found at {model_path}. "
                "Did you copy it into ae/src/ before building the container?"
            )

        import torch
        self.model = torch.jit.load(model_path, map_location="cpu")
        self.model.eval()
        self.prev_vcs = [np.zeros((7, 5, 25), dtype=np.float32) for _ in range(1)]  # frame_stack-1 = 1
        self.frame_stack = 2  # Must match training
        print(f"[brightfizz] ✅ Loaded model.pt from {model_path}")

    def ae(self, observation: dict) -> int:
        # Reset frame buffer on new round
        if observation.get("step", 0) == 0:
            self.prev_vcs = [np.zeros((7, 5, 25), dtype=np.float32) for _ in range(self.frame_stack - 1)]
        return self._model_inference(observation)

    def _model_inference(self, observation: dict) -> int:
        """Run inference using the GA-trained TorchScript model.
        
        Uses COMPACT observation format matching train_ga.py defaults:
        agent_viewcone + direction + location + health + bombs + action_mask = 886
        Handles both old (float) and new (array) health/bombs format.
        """
        import numpy as np
        import torch

        def _safe(v, default=0.0):
            """Extract scalar from value that may be float, int, list, or array."""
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

        # Agent viewcone only (compact mode)
        vc = np.asarray(observation.get("agent_viewcone", np.zeros((7, 5, 25))), dtype=np.float32)
        
        # Frame stacking: include previous viewcones
        frames = [vc.ravel()]
        for pvc in self.prev_vcs:
            frames.append(np.asarray(pvc, dtype=np.float32).ravel())
        
        am = observation.get("action_mask", [1] * 6)

        # location is always [x, y]
        loc = observation.get("location", [0, 0])
        
        # Key scalars — training uses frame_stack=2: vc(875)×2 + direction(1) + loc_xy(2) + health(1) + bombs(1) + am(6) = 1761
        scalars = _arr(
            _safe(observation.get("direction"), 0) / 4.0,
            _safe(loc[0] if hasattr(loc, '__getitem__') else loc, 0) / 16.0,
            _safe(loc[1] if hasattr(loc, '__getitem__') and len(loc) > 1 else 0, 0) / 16.0,
            _safe(observation.get("health"), 60.0) / 60.0,
            _safe(observation.get("team_bombs"), 0) / 10.0,
        )
        
        features = np.concatenate(frames + [scalars, _arr(*am)]).astype(np.float32)

        # Update frame buffer
        self.prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(self.prev_vcs) > self.frame_stack - 1:
            self.prev_vcs.pop(0)

        with torch.no_grad():
            tensor = torch.from_numpy(features).unsqueeze(0).float()
            q_values = self.model(tensor).squeeze(0).numpy()

        am_np = np.asarray(am, dtype=np.float32)
        return int(np.argmax(np.where(am_np > 0.5, q_values, -np.inf)))
