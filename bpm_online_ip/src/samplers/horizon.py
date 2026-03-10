import numpy as np
from scipy.stats import nbinom
from .base import HorizonSampler

class NegBinHorizonSampler(HorizonSampler):
    def __init__(self, r=None, p=None, mean=None):
        if mean is not None:
            self.r = r
            self.p = r / (r + mean)
            self._mean = mean
        else:
            self.r = r
            self.p = p
            self._mean = r * (1 - p) / p

    def sample(self, rng):
        return rng.negative_binomial(self.r, self.p)

    def mean(self):
        return self._mean

    def conditional_mean(self, t):
        # numerical computation
        max_k = int(self._mean * 5 + 100)
        ks = np.arange(t+1, max_k)
        pmf = nbinom.pmf(ks, self.r, self.p)
        survival = 1 - nbinom.cdf(t, self.r, self.p)

        if survival == 0:
            return self._mean

        return np.sum(ks * pmf) / survival