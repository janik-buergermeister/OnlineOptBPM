import numpy as np
from gurobipy import GRB
from .rolling_horizon import RollingHorizonPolicy


class RollingIPPolicy(RollingHorizonPolicy):
    """
    Integer programming formulation for rolling horizon.
    
    Uses binary variables to enforce integrality directly in the solver.
    Generally more robust but slower than LP + rounding.
    """

    def _get_variable_type(self):
        """IP variables are binary"""
        return GRB.BINARY

    def _extract_current_decision(self, x0_solution, x0_vars, A_now, n):
        """Extract decision from binary solution"""
        # Find the index with value > 0.5 (should be exactly 1 by constraint)
        for i in range(n):
            if x0_solution[i] > 0.5:
                return i
        # Fallback (should not occur for feasible solution)
        return n - 1