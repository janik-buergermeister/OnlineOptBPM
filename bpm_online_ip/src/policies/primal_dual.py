import numpy as np
from .base import OnlinePolicy
import gurobipy as gp
from gurobipy import GRB

class PrimalDualPolicy(OnlinePolicy):

    def __init__(self, instance, horizon_sampler, arrival_sampler, params=None, init_duals=True):
        super().__init__(instance, horizon_sampler, arrival_sampler, params)

        m = len(instance.b)
        if init_duals:
            try:
                self.lambda_vec = self.initialize_dual_prices_from_samples(instance, arrival_sampler)
            except Exception as e:
                print(f"Error during dual price initialization: {e}")
                print("Falling back to zero initialization.")
                self.lambda_vec = np.zeros(m)
        else:
            self.lambda_vec = np.zeros(m)

        self.eta = self.params.get("eta", 0.5)
        self.mode = self.params.get("mode", "dynamic")
        self.period = self.params.get("period", 1)

    def initialize_dual_prices_from_samples(self, instance, arrival_sampler):
        """
        Initialize dual prices using a sampled offline LP relaxation.

        Parameters
        ----------
        instance : object
            Must contain:
                mean_T : int              # expected horizon length
                b : np.array (m,)        # resource capacities
        arrival_sampler : object
            Arrival sampler with a sample(rng) method returning (c_t, A_t):
                c_t : (K,) cost vector for configurations
                A_t : (m, K) resource consumption matrix

        Returns
        -------
        lambda_init : np.array (m,)
            Dual prices for resources (guaranteed non-negative).
        """

        T = instance.mean_T
        b = instance.b
        m = len(b)

        # Sample arrivals
        c_list = []
        A_list = []
        rng = np.random.RandomState(seed=42)  # Use fixed seed for reproducibility

        for _ in range(T):
            c_t, A_t = arrival_sampler.sample(rng)
            c_list.append(c_t)
            A_list.append(A_t)

        K = len(c_list[0])  # number of configurations

        # Build LP
        model = gp.Model()
        model.setParam("OutputFlag", 0)

        # Decision variables: x[t,k]
        x = model.addVars(T, K, lb=0, ub=1, name="x")

        # Objective
        model.setObjective(
            gp.quicksum(c_list[t][k] * x[t, k] for t in range(T) for k in range(K)),
            GRB.MINIMIZE
        )

        # Each arrival chooses one configuration (LP relaxation)
        for t in range(T):
            model.addConstr(
                gp.quicksum(x[t, k] for k in range(K)) == 1,
                name=f"assign_{t}"
            )

        # Resource capacity constraints
        cap_constr = []
        for i in range(m):
            constr = model.addConstr(
                gp.quicksum(A_list[t][i, k] * x[t, k]
                            for t in range(T)
                            for k in range(K)) <= b[i],
                name=f"capacity_{i}"
            )
            cap_constr.append(constr)

        model.optimize()

        # Extract dual prices and validate
        lambda_init = np.array([constr.Pi for constr in cap_constr])
        
        # Handle sign convention differences across LP formulations/solvers.
        # if np.any(lambda_init < -1e-6):  # allow small numerical tolerance
        #     negative_count = np.sum(lambda_init < 0)
        #     print(f"Warning: {negative_count} negative dual prices detected in initialization.")
        #     print(f"  Raw duals: {lambda_init}")
        #     print("  Taking absolute values to use dual magnitudes as scarcity prices.")

        lambda_init = np.abs(lambda_init)
        # print(f"  Processed duals: {lambda_init}")
        
        # # Check if all duals are zero (potential issue)
        # if np.allclose(lambda_init, 0.0):
        #     print("Warning: All initialized dual prices are zero. Constraints may not be binding.")
        # else:
        #     print(f"Dual prices initialized: {lambda_init}")

        return lambda_init

    def step(self, c_t, A_t):
        m, n = A_t.shape

        T_hat = self.horizon_sampler.conditional_mean(self.t)

        feasible = [
            i for i in range(n)
            if np.all(A_t[:, i] <= self.remaining_capacity)
        ]

        if not feasible:
            decision = n - 1  # fallback
        else:
            def reduced_cost(i):
                return c_t[i] + self.lambda_vec @ A_t[:, i]

            decision = min(feasible, key=reduced_cost)

        # update dual variables
        if decision != n - 1:
            self._update_duals(A_t[:, decision], T_hat)

        self.t += 1
        return decision

    def _update_duals(self, consumption, T_hat):
        target = self.instance.b / max(T_hat, 1)

        if self.mode == "static":
            return

        if self.mode == "periodic":
            if self.t % self.period != 0:
                return

        # dynamic or periodic trigger
        gradient = consumption - target
        self.lambda_vec = np.maximum(
            self.lambda_vec + self.eta * gradient,
            0.0
        )