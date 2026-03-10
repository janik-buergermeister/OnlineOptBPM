import numpy as np
from .base import ArrivalSampler

class HospitalArrivalSampler(ArrivalSampler):
    def __init__(self, A_matrix, k, lam, fallback_penalty=0):
        self.A = A_matrix
        self.k = k
        self.lam = lam
        self.fallback_penalty = fallback_penalty

    def sample(self, rng):
        y = rng.weibull(self.k) * self.lam
        y  = min(y, 10)
        
        sum_A = np.sum(self.A, axis=1)
        c_t = y * sum_A
        c_t[-1] = (1+y) * self.fallback_penalty
        A_t = y * self.A.T
        return c_t, A_t