import numpy as np
from abc import ABC, abstractmethod

class OnlinePolicy(ABC):
    def __init__(self, instance, horizon_sampler, arrival_sampler, params=None):
        self.instance = instance
        self.horizon_sampler = horizon_sampler
        self.arrival_sampler = arrival_sampler
        self.params = params or {}

        self.remaining_capacity = instance.b.copy()
        self.t = 0

    @abstractmethod
    def step(self, c_t, A_t):
        pass