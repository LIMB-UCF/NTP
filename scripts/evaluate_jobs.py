"""
Evaluate completed jobs on validation or explicitly authorized test partitions.
"""
import argparse
from ntp.experiments.selection import resolve_jobs
from ntp.training.trainer import evaluate_run
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--results', default='results/runs')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--partition', choices=['validation', 'test'], default='test')
    p.add_argument('--authorize-test', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.partition == 'test' and (not a.authorize_test):
        p.error('Test evaluation requires --authorize-test after configuration selection')
    for c, run, s in resolve_jobs(a.jobs, a.results):
        if (run / f'{a.partition}.json').exists() and (not a.overwrite):
            print('Skip', run)
            continue
        print(run, evaluate_run(run, a.device, a.partition)['accuracy'])
