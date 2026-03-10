import numpy as np
from collections import defaultdict

def evaluate_policy(instances, offline_solutions, policy_class, horizon_sampler, arrival_sampler, params, initial_capacity):
    ratios = []
    decision_counts = defaultdict(int)
    total_decisions = 0
    utilizations = []

    for instance, offline in zip(instances, offline_solutions):
        policy = policy_class(instance, horizon_sampler, arrival_sampler, params)
        online_cost = 0

        for t in range(instance.T):
            c_t = instance.c[t]
            A_t = instance.A[t]

            decision = policy.step(c_t, A_t)
            online_cost += c_t[decision]
            policy.remaining_capacity -= A_t[:, decision]
            
            # Track decision frequency
            decision_counts[decision] += 1
            total_decisions += 1

        ratios.append(online_cost / offline)
        
        # Calculate resource utilization: (initial - remaining) / initial * 100
        capacity_used = initial_capacity - policy.remaining_capacity
        utilization = (capacity_used / initial_capacity) * 100
        utilizations.append(utilization)
        # print(f"Online={online_cost:.2f}, Offline={offline:.2f}")

    # Calculate decision frequencies as percentages
    decision_freq = {k: (v / total_decisions * 100) for k, v in decision_counts.items()}
    
    # Calculate resource utilization statistics
    utilization_array = np.array(utilizations)
    util_mean = np.mean(utilization_array, axis=0)
    util_std = np.std(utilization_array, axis=0)
    
    return np.mean(ratios), np.std(ratios), decision_freq, util_mean, util_std