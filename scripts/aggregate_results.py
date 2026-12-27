"""
Aggregate completed runs from a job list into per-run and grouped CSV summaries.
"""
import argparse
from ntp.experiments.aggregation import aggregate
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--results', default='results/runs')
    p.add_argument('--output', required=True)
    p.add_argument('--partition', choices=['validation', 'test'], default='test')
    a = p.parse_args()
    aggregate(a.jobs, a.results, a.output, a.partition)
