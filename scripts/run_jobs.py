"""
Execute a job list with optional resumption, dry-run, and failure handling.
"""
import argparse
from ntp.experiments.runner import run_jobs
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--results', default='results/runs')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--keep-going', action='store_true')
    a = p.parse_args()
    run_jobs(a.jobs, a.device, a.results, a.resume, a.dry_run, a.keep_going)
