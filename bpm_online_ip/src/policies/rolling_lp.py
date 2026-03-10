import numpy as np
from gurobipy import GRB
from .rolling_horizon import RollingHorizonPolicy


class RollingLPPolicy(RollingHorizonPolicy):
    """
    LP relaxation with rounding heuristic for rolling horizon.
    
    Uses continuous variables [0,1] and applies rounding heuristic
    to obtain integer solutions.
    """

    def _get_variable_type(self):
        """LP variables are continuous"""
        return GRB.CONTINUOUS

    def _extract_current_decision(self, x0_lp, x0_vars, A_now, n):
        """Extract decision using rounding heuristic for LP solution"""
        # Check if solution is already integral
        is_integral = np.allclose(x0_lp, np.round(x0_lp))
        if is_integral:
            return np.argmax(x0_lp)

        # Rounding heuristic: try rounded candidates in order of LP value
        sorted_indices = np.argsort(x0_lp)[::-1]
        for idx in sorted_indices:
            candidate = np.zeros(n)
            candidate[idx] = 1.0
            if self._is_feasible_candidate(candidate, A_now):
                return idx

        # Fallback: return highest LP value
        return np.argmax(x0_lp)

    def _is_feasible_candidate(self, x0_candidate, A_now):
        """Check if a candidate solution satisfies capacity constraints"""
        import gurobipy as gp
        n = len(x0_candidate)
        m = len(self.remaining_capacity)

        model = gp.Model()
        model.setParam("OutputFlag", 0)

        for r in range(m):
            lhs = gp.quicksum(A_now[r, i] * x0_candidate[i] for i in range(n))
            model.addConstr(lhs <= self.remaining_capacity[r])

        model.optimize()
        return model.status == gp.GRB.OPTIMAL