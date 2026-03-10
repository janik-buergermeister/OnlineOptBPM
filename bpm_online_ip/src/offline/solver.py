import gurobipy as gp
from gurobipy import GRB

def solve_offline(instance):
    T = instance.T
    n = len(instance.c[0])
    m = len(instance.b)

    model = gp.Model()
    model.setParam("OutputFlag", 0)

    x = model.addVars(T, n, vtype=GRB.BINARY)

    model.setObjective(
        gp.quicksum(instance.c[t][i] * x[t,i]
                    for t in range(T)
                    for i in range(n))
    )

    for r in range(m):
        model.addConstr(
            gp.quicksum(instance.A[t][r,i] * x[t,i]
                        for t in range(T)
                        for i in range(n))
            <= instance.b[r]
        )

    for t in range(T):
        model.addConstr(gp.quicksum(x[t,i] for i in range(n)) == 1)

    model.optimize()
    return model.ObjVal