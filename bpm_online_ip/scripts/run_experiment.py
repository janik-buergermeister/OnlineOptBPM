import numpy as np
import pandas as pd
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import *
from src.samplers.horizon import NegBinHorizonSampler
from src.samplers.hospital_arrival import HospitalArrivalSampler
from src.instances.generator import InstanceGenerator
from src.policies.conservative import ConservativePolicy
from src.policies.greedy import GreedyPolicy
from src.policies.primal_dual import PrimalDualPolicy
from src.policies.random import RandomPolicy
from src.policies.rolling_ip import RollingIPPolicy
from src.policies.rolling_lp import RollingLPPolicy
from src.metrics.evaluation import evaluate_policy
from src.experiment.runner import ExperimentRunner

from src.offline.solver import solve_offline

def capacity_fn(mu):
    return np.array([
        1.17*mu + 8.5,
        1.75*mu + 12,
        4.68*mu + 32.5
    ])

A_matrix = np.array([
    [1, 0, 0],
    [0.5, 1.5, 0],
    [0.75, 0, 2],
    [0.5, 1, 2],
    [0,0,0]
])

FIXED_MU = 90
beta_values = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]

def capacity_fn_new(mu, beta):
    base = mu * beta
    # TODO try [1, 3, 9]
    return 0.5*np.array([1, 2, 4]) * base


FALLBACK_PENALTY = 10.0  # Penalty for using the fallback option

results = []

for beta in beta_values:
    mu = FIXED_MU
    horizon = NegBinHorizonSampler(r=DEFAULT_R, mean=mu)
    arrival = HospitalArrivalSampler(
        A_matrix,
        DEFAULT_WEIBULL_K,
        DEFAULT_WEIBULL_LAMBDA,
        fallback_penalty=FALLBACK_PENALTY
    )

    # Create capacity function with current beta
    capacity_fn_beta = lambda m, b=beta: capacity_fn_new(m, b)
    initial_capacity = capacity_fn_beta(mu)
    
    generator = InstanceGenerator(horizon, arrival, capacity_fn_beta)
    runner = ExperimentRunner(generator)

    instances = runner.generate_instances(N_INSTANCES, SEED)

    # Solve offline instances once (not part of policy runtime)
    offline_start = time.time()
    offline_solutions = [solve_offline(instance) for instance in instances]
    offline_time = time.time() - offline_start
    print(f"mu={mu:.1f}, beta={beta:.2f}: Offline solving completed in {offline_time:.2f}s")

    # Define base policies
    base_policies = [
        ('Conservative', ConservativePolicy, None),
        ('Greedy', GreedyPolicy, None),
        ('Random', RandomPolicy, None),
    ]

    # Tuned PrimalDual policy from sweep results
    primal_dual_policy = [
        ('PrimalDual', PrimalDualPolicy, {"eta": 0.5, "mode": "periodic", "period": 1})
    ]

    # Define rolling horizon policies with lookahead sweep
    lookahead_values = [None]  # None = full lookahead
    rolling_policies = []
    
    for lookahead in lookahead_values:
        lookahead_str = 'Full' if lookahead is None else str(lookahead)
        params = {"max_horizon": lookahead} if lookahead is not None else None
        # rolling_policies.append((f'RollingMILP_H{lookahead_str}', RollingIPPolicy, params))
        rolling_policies.append((f'RollingLP_H{lookahead_str}', RollingLPPolicy, params))

    # Combine all policies
    policies = base_policies + primal_dual_policy + rolling_policies

    for policy_name, policy_class, params in policies:
        start_time = time.time()
        mean, std, decision_freq, util_mean, util_std = evaluate_policy(instances, offline_solutions, policy_class, horizon, arrival, params, initial_capacity)
        elapsed_time = time.time() - start_time
        
        # Format decision frequencies for logging
        freq_str = ", ".join([f"D{k}:{v:.1f}%" for k, v in sorted(decision_freq.items())])
        
        # Format resource utilization for logging
        util_str = ", ".join([f"R{i}:{util_mean[i]:.1f}%±{util_std[i]:.1f}%" for i in range(len(util_mean))])
        
        # Create result entry with base data
        result_entry = {
            'mu': mu,
            'beta': beta,
            'policy': policy_name,
            'ecr_mean': mean,
            'ecr_std': std,
            'runtime_seconds': elapsed_time
        }
        
        # Add decision frequencies as separate columns
        for decision_idx, freq in decision_freq.items():
            result_entry[f'decision_{decision_idx}_freq'] = freq
        
        # Add resource utilization as separate columns
        for resource_idx, util in enumerate(util_mean):
            result_entry[f'resource_{resource_idx}_utilization_mean'] = util
            result_entry[f'resource_{resource_idx}_utilization_std'] = util_std[resource_idx]
        
        results.append(result_entry)
        
        print(f"mu={mu:.1f}, beta={beta:.2f}, {policy_name:25s}: ECR={mean:.3f} ± {std:.3f}, Runtime={elapsed_time:.2f}s, Decisions=[{freq_str}], Utilization=[{util_str}]")

# Create DataFrame and save to CSV
df = pd.DataFrame(results)
output_path = Path(__file__).parent.parent / 'data' / 'experiment_results.csv'
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)
print(f"\nResults saved to {output_path}")
print(df)