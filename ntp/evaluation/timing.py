"""Measure warmed-up inference throughput on prepared inputs."""
import time, torch
from ntp.data.batching import logical_batches, microbatches, forward_trials

def sync(device):
    """Synchronize the device if it is a CUDA device."""
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)

@torch.no_grad()
def throughput(model, ds, ids, device, limit_batches=None):
    """Measure warmed-up batched inference throughput and peak allocated GPU memory on prepared inputs."""
    model.eval()
    c = ds.cfg
    batches = list(logical_batches(ids, c.batch_size))
    if limit_batches:
        batches = batches[:limit_batches]
    if not batches:
        raise ValueError('No evaluation batches')
    for micro in microbatches(ds, batches[0], c.eval_activation_budget):
        forward_trials(model, ds, micro, device)
    sync(device)
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t = time.perf_counter()
    n = 0
    sizes = []
    for batch in batches:
        for micro in microbatches(ds, batch, c.eval_activation_budget):
            out, *_ = forward_trials(model, ds, micro, device)
            out.argmax(1).cpu()
            n += len(micro)
            sizes.append(len(micro))
    sync(device)
    elapsed = time.perf_counter() - t
    return dict(spiking_backend=c.spiking_backend, microbatch_strategy=c.microbatch_strategy, matmul_precision=c.matmul_precision, samples=n, seconds=elapsed, samples_per_second=n / elapsed, amortized_ms_per_sample=1000 * elapsed / n, logical_batch_size=c.batch_size, actual_microbatch_min=min(sizes), actual_microbatch_max=max(sizes), peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if torch.device(device).type == 'cuda' else None, scope='prepared spikes/rates through CPU predictions; excludes encoding, cache creation and instrumentation')
