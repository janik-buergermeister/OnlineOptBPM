import numpy as np
import gurobipy as gp
from gurobipy import GRB
from abc import abstractmethod
from .base import OnlinePolicy


class RollingHorizonPolicy(OnlinePolicy):
    """
    Base class for rolling horizon policies that unifies LP and IP variants.
    
    Common logic:
    - Sampling future arrivals
    - Setting up optimization problem
    - Extracting and validating solutions
    
    Subclasses override:
    - _get_variable_type(): return variable type (CONTINUOUS for LP, BINARY for IP)
    - _extract_current_decision(x0): extract decision from optimized x0
    """

    def __init__(self, instance, horizon_sampler, arrival_sampler, params=None):
        super().__init__(instance, horizon_sampler, arrival_sampler, params)
        self.arrival_sampler = arrival_sampler
        self.rng = self.params.get("rng", np.random.default_rng())
        # Optional speedup: set Gurobi parameters
        self.gurobi_params = self.params.get("gurobi_params", {
            "OutputFlag": 0,
            "TimeLimit": self.params.get("solver_time_limit", 60)
        })

    def step(self, c_t, A_t):
        """Common step logic for both LP and IP variants"""
        T_hat = int(self.horizon_sampler.conditional_mean(self.t))
        future_steps = max(T_hat - self.t - 1, 0)

        # Sample future arrivals
        future_c, future_A = self._sample_future(future_steps)

        decision = self._solve_truncated(c_t, A_t, future_c, future_A)
        self.t += 1
        return decision

    def _sample_future(self, num_steps):
        """Sample future costs and constraints"""
        # Cap horizon if max_horizon parameter is set (None = no cap)
        max_horizon = self.params.get("max_horizon", None)
        if max_horizon is not None:
            num_steps = min(num_steps, max_horizon)
        
        future_c = []
        future_A = []
        for _ in range(num_steps):
            c_future, A_future = self.arrival_sampler.sample(self.rng)
            future_c.append(c_future)
            future_A.append(A_future)
        return future_c, future_A

    def _solve_truncated(self, c_now, A_now, future_c, future_A):
        """Build and solve the truncated horizon optimization problem"""
        T_future = len(future_c)
        n = len(c_now)
        m = len(self.remaining_capacity)

        model = gp.Model()
        for key, value in self.gurobi_params.items():
            model.setParam(key, value)

        # Decision variables - type defined by subclass
        var_type = self._get_variable_type()
        if var_type == GRB.CONTINUOUS:
            x0 = model.addVars(n, lb=0, ub=1, vtype=var_type)
            x_future = [
                model.addVars(n, lb=0, ub=1, vtype=var_type)
                for _ in range(T_future)
            ]
        else:  # GRB.BINARY
            x0 = model.addVars(n, vtype=var_type)
            x_future = [
                model.addVars(n, vtype=var_type)
                for _ in range(T_future)
            ]

        # Objective: minimize total cost
        obj = gp.quicksum(c_now[i] * x0[i] for i in range(n))
        for t in range(T_future):
            obj += gp.quicksum(future_c[t][i] * x_future[t][i] for i in range(n))
        model.setObjective(obj)

        # Assignment constraints: exactly one item selected per time step
        model.addConstr(gp.quicksum(x0[i] for i in range(n)) == 1)
        for t in range(T_future):
            model.addConstr(gp.quicksum(x_future[t][i] for i in range(n)) == 1)

        # Capacity constraints
        for r in range(m):
            lhs = gp.quicksum(A_now[r, i] * x0[i] for i in range(n))
            for t in range(T_future):
                lhs += gp.quicksum(future_A[t][r, i] * x_future[t][i] for i in range(n))
            model.addConstr(lhs <= self.remaining_capacity[r])

        model.optimize()

        # Extract and validate solution
        x0_solution = np.array([x0[i].X for i in range(n)])
        decision = self._extract_current_decision(x0_solution, x0, A_now, n)

        return decision

    @abstractmethod
    def _get_variable_type(self):
        """Return Gurobi variable type: GRB.CONTINUOUS or GRB.BINARY"""
        pass

    @abstractmethod
    def _extract_current_decision(self, x0_solution, x0_vars, A_now, n):
        """Extract decision from the optimized solution"""
        pass
