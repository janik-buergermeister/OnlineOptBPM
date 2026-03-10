from abc import ABC, abstractmethod

class HorizonSampler(ABC):
    @abstractmethod
    def sample(self, rng):
        pass

    @abstractmethod
    def mean(self):
        pass

    @abstractmethod
    def conditional_mean(self, t):
        pass


class ArrivalSampler(ABC):
    @abstractmethod
    def sample(self, rng):
        pass