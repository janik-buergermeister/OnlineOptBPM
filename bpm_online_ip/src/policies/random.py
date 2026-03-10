import numpy as np
from .base import OnlinePolicy


class RandomPolicy(OnlinePolicy):
    def step(self, c_t, A_t):
        feasible = [
            i for i in range(len(c_t))
            if np.all(A_t[:, i] <= self.remaining_capacity)
        ]

        if not feasible:
            return len(c_t) - 1  # fallback

        rng = self.params.get("rng", np.random.default_rng())
        return rng.choice(feasible)