import numpy as np
from .base import OnlinePolicy


class ConservativePolicy(OnlinePolicy):
    def step(self, c_t, A_t):
        feasible = [
            i for i in range(len(c_t)-1)
            if np.all(A_t[:, i] <= self.remaining_capacity)
        ]
        if len(feasible) == 0:
            return len(c_t) - 1  # fallback option
        
        return max(feasible, key=lambda i: c_t[i])