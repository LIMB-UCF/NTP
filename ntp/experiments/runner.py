"""
Execute independent training jobs from a saved configuration list.
"""
import json, traceback, time
from pathlib import Path
from ntp.config import Config, identity
from ntp.data.storage import Packed, atomic_json
from ntp.training.trainer import train

def run_jobs(path, device, results='results/runs', resume=False, dry_run=False, keep_going=False):
    """Run or preview saved jobs, optionally resume training, and record failures."""
    jobs = json.loads(Path(path).read_text())
    packed = None
    lastpath = None
    failures = []
    for i, j in enumerate(jobs):
        c = Config.from_dict(j)
        print(f'[{i + 1}/{len(jobs)}] {c.model} {c.input_duration} seed={c.seed} width={c.hidden_width} window={c.window_ms} stride={c.stride_ms} backend={c.spiking_backend} grouping={c.microbatch_strategy} precision={c.matmul_precision} lr={c.learning_rate} clip={c.gradient_clip_norm} split={c.split}', flush=True)
        if dry_run:
            continue
        try:
            if lastpath != c.data:
                packed = Packed(c.data)
                lastpath = c.data
            train(c, device, results, resume, packed=packed)
        except Exception as e:
            failures.append(dict(job=j, error=repr(e), traceback=traceback.format_exc()))
            traceback.print_exc()
            atomic_json(Path(results).parent / 'failures' / f'{Path(path).stem}-{time.time_ns()}.json', failures)
            if not keep_going:
                raise
    if failures:
        raise RuntimeError(f'{len(failures)} jobs failed; see failures logs')
