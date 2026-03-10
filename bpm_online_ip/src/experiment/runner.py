import numpy as np

class ExperimentRunner:
    def __init__(self, generator):
        self.generator = generator

    def generate_instances(self, n, seed):
        rng = np.random.default_rng(seed)
        return [self.generator.generate(rng) for _ in range(n)]