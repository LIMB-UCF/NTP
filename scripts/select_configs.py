"""
Select classifier configurations using completed validation evaluations.
"""
import argparse
from ntp.experiments.selection import select
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', nargs='+', required=True)
    p.add_argument('--results', default='results/runs')
    p.add_argument('--output', required=True)
    p.add_argument('--previous')
    a = p.parse_args()
    select(a.jobs, a.results, a.output, a.previous)
