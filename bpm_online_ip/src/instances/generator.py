from .instance import OnlineInstance

class InstanceGenerator:
    def __init__(self, horizon_sampler, arrival_sampler, capacity_fn):
        self.horizon_sampler = horizon_sampler
        self.arrival_sampler = arrival_sampler
        self.capacity_fn = capacity_fn

    def generate(self, rng):
        T = self.horizon_sampler.sample(rng)
        mean_T = self.horizon_sampler.mean()

        c_list, A_list = [], []

        for _ in range(T):
            c_t, A_t = self.arrival_sampler.sample(rng)
            c_list.append(c_t)
            A_list.append(A_t)

        b = self.capacity_fn(mean_T)

        return OnlineInstance(T, c_list, A_list, b, mean_T)