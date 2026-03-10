# BPM Online IP

Online Optimization for Business Process Management with Integer Programming

## Project Overview

This project implements online optimization algorithms for business process management, focusing on dynamic resource allocation and policy learning.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

See `scripts/run_experiment.py` for example usage.

## Structure

- `src/samplers/`: Data sampling and horizon generation
- `src/instances/`: Problem instance definitions and generation
- `src/policies/`: Policy implementations (greedy, random, conservative, etc.)
- `src/offline/`: Offline optimization solvers
- `src/metrics/`: Evaluation metrics
- `src/experiment/`: Experiment runner framework
- `scripts/`: Executable scripts
