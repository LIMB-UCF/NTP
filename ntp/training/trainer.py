"""One validation-driven trainer. A microbatch is a memory optimization, not an optimizer step."""
import csv, random, time, platform, importlib.metadata, json, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ntp.config import identity
from ntp.data.storage import Packed, atomic_json
from ntp.data.splits import load
from ntp.data.dataset import Dataset
from ntp.data.batching import logical_batches, microbatches, forward_trials
from ntp.models.factory import make_model
from ntp.training.objectives import weighted_loss, correctness
from ntp.training.stopping import Stopper
from ntp.training.checkpoints import save_torch, load_torch, rng_state, restore_rng
from ntp.evaluation.evaluator import evaluate
from ntp.evaluation.timing import sync

def setup(cfg, device):
    """Initialize random seeds, numerical settings, and the requested execution device."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.backends.cudnn.benchmark = False
    device = torch.device(device)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA requested but unavailable; check PyTorch installation')
    if cfg.spiking_backend == 'fused':
        from ntp.models.fused_lif import require_fused
        require_fused(device)
    return device

def environment(device):
    """Return software versions, platform, and device information."""
    versions = {}
    for pkg in ('torch', 'snntorch', 'triton', 'numpy', 'pandas', 'scikit-learn'):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return dict(python=sys.version, platform=platform.platform(), packages=versions, device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None, cuda=torch.version.cuda)

def epoch(model, ds, ids, device, optimizer=None, generator=None, limit_batches=None, progress=False):
    """Run a training or validation epoch with trial-normalized microbatch loss and aggregate metrics."""
    train = optimizer is not None
    model.train(train)
    c = ds.cfg
    eligible = ds.eligible(ids)
    total = torch.zeros(4, device=device, dtype=torch.float64)
    n = 0
    nb = 0
    clipped_updates = 0
    max_raw_gradient_norm = 0.0
    for batch in logical_batches(eligible, c.batch_size, train, generator, c.drop_last if train else False):
        if limit_batches is not None and nb >= limit_batches:
            break
        if train:
            optimizer.zero_grad(set_to_none=True)
        denominator = float(np.sum(1.0 / ds.lengths[batch], dtype=np.float64))
        with torch.set_grad_enabled(train):
            for micro in microbatches(ds, batch, c.activation_budget if train else c.eval_activation_budget):
                out, _, lengths, y, _ = forward_trials(model, ds, micro, device)
                numerator, weight = weighted_loss(out, y, lengths)
                if train:
                    (numerator / denominator).backward()
                a, b = correctness(out.detach(), y)
                total += torch.stack([numerator.detach(), weight.detach(), a, b]).to(torch.float64)
                n += len(micro)
        if train:
            if c.gradient_clip_norm is not None:
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), c.gradient_clip_norm, error_if_nonfinite=True).item())
                clipped_updates += int(norm > c.gradient_clip_norm)
                max_raw_gradient_norm = max(max_raw_gradient_norm, norm)
            optimizer.step()
        nb += 1
        if progress and nb % 25 == 0:
            print(f'  {nb} batches, {n} trials', flush=True)
    if not n:
        raise ValueError('No trials processed; adjust batch size or drop_last for small datasets')
    loss, w, correct, typ = total.cpu().tolist()
    if not np.isfinite(loss) or not np.isfinite(w) or w <= 0:
        raise FloatingPointError('Nonfinite epoch loss or invalid weights; inspect learning rate and input data')
    result = dict(loss=loss / w, accuracy=100 * correct / n, type_accuracy=100 * typ / n, n=n, batches=nb)
    if train and c.gradient_clip_norm is not None:
        result.update(clipped_updates=clipped_updates, clipped_fraction=clipped_updates / nb, max_raw_gradient_norm=max_raw_gradient_norm)
    return result

def write_history(path, history):
    """Write the epoch history to CSV through a file replacement."""
    if not history:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0]))
        wr.writeheader()
        wr.writerows(history)
    tmp.replace(path)

def train(cfg, device='cuda:0', results='results/runs', resume=False, packed=None, measure_throughput=True):
    """Train or resume a configured run, select the best validation checkpoint, and save its evaluation."""
    device = setup(cfg, device)
    data = packed or Packed(cfg.data)
    splits, meta = load(data, cfg.split)
    if meta['seed'] != cfg.seed:
        raise ValueError('Configuration seed differs from split seed')
    if not meta['complete']:
        raise ValueError('Training requires a complete split')
    runid, prov, full = identity(cfg, data.digest)
    run = Path(results) / runid
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'config.json').exists():
        old = json.loads((run / 'config.json').read_text())
        if old['run_sha256'] != full:
            raise ValueError('Run ID collision')
    else:
        atomic_json(run / 'config.json', dict(config=cfg.to_dict(), stride_ms=cfg.stride_ms, run_id=runid, run_sha256=full, split_metadata=meta, **prov))
    if (run / 'summary.json').exists():
        print(f'Skip complete: {run}', flush=True)
        return run
    if (run / 'last_checkpoint.pt').exists() and (not resume):
        raise RuntimeError(f'Incomplete run {run}; use --resume')
    ds = Dataset(data, cfg)
    model = make_model(cfg).to(device)
    if hasattr(model, 'validate_backend'):
        model.validate_backend()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=cfg.lr_factor, patience=cfg.lr_patience, threshold=0.001, threshold_mode='rel')
    generator = torch.Generator().manual_seed(cfg.seed)
    stop = Stopper()
    history = []
    start = 1
    reason = None
    envs = [environment(device)]
    last = run / 'last_checkpoint.pt'
    if last.exists():
        saved = load_torch(last, device, trusted_state=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        stop = Stopper(**saved['stopper'])
        history = saved['history']
        start = saved['epoch'] + 1
        restore_rng(saved['rng'], generator)
        reason = saved['reason']
        envs = saved['environments'] + [environment(device)]
        save_torch(run / 'best_model.pt', saved['best_model'])
    else:
        saved = None
    best_weights = saved['best_model'] if saved else None
    print(f'Run {runid}: {cfg.model} {cfg.input_duration} width={cfg.hidden_width} window={cfg.window_ms} stride={cfg.stride_ms} on {device}; split {meta}', flush=True)
    if not reason:
        for ep in range(start, cfg.max_epochs + 1):
            sync(device)
            t = time.perf_counter()
            lr = optimizer.param_groups[0]['lr']
            tr = epoch(model, ds, splits['train'], device, optimizer, generator, progress=True)
            sync(device)
            train_seconds = time.perf_counter() - t
            va = epoch(model, ds, splits['val'], device)
            sync(device)
            seconds = time.perf_counter() - t
            scheduler.step(va['loss'])
            improved = stop.update(va['accuracy'], va['loss'], ep)
            if improved:
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append(dict(epoch=ep, learning_rate=lr, train_seconds=train_seconds, epoch_seconds=seconds, **{'train_' + k: v for k, v in tr.items()}, **{'val_' + k: v for k, v in va.items()}))
            reason = stop.reason(ep, cfg)
            save_torch(last, dict(epoch=ep, model=model.state_dict(), best_model=best_weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), stopper=asdict(stop), history=history, rng=rng_state(generator), reason=reason, environments=envs))
            if improved:
                save_torch(run / 'best_model.pt', best_weights)
            write_history(run / 'history.csv', history)
            print(f"Epoch {ep} | train {tr['accuracy']:.3f}% | val {va['accuracy']:.3f}% loss {va['loss']:.5f} | {seconds:.1f}s | best epoch {stop.best_epoch}", flush=True)
            if reason:
                break
    if best_weights is None:
        raise RuntimeError('No best checkpoint')
    model.load_state_dict(best_weights)
    write_history(run / 'history.csv', history)
    result = evaluate(model, ds, splits['val'], device, run, 'validation', measure_throughput)
    atomic_json(run / 'summary.json', dict(status='complete', run_id=runid, best_epoch=stop.best_epoch, stopping_epoch=history[-1]['epoch'], stopping_reason=reason, training_seconds=sum((h['epoch_seconds'] for h in history)), validation=result, environments=envs))
    print(f"Complete {run} | validation {result['accuracy']:.3f}%", flush=True)
    return run

def evaluate_run(run, device='cuda:0', partition='test', data_override=None, output=None, measure_throughput=True):
    """Verify a completed run and evaluate its best checkpoint on the specified partition or matching perturbed dataset."""
    from ntp.config import Config
    run = Path(run)
    info = json.loads((run / 'config.json').read_text())
    cfg = Config.from_dict(info['config'])
    device = setup(cfg, device)
    if not (run / 'summary.json').exists():
        raise ValueError('Run incomplete')
    clean = Packed(cfg.data)
    splits, _ = load(clean, cfg.split)
    data = Packed(data_override) if data_override else clean
    if not np.array_equal(clean.sample_ids, data.sample_ids):
        raise ValueError('Evaluation dataset identities differ')
    if clean.digest != info['data_sha256']:
        raise ValueError('Training dataset fingerprint differs')
    _, _, full = identity(cfg, clean.digest)
    if full != info['run_sha256']:
        raise ValueError('Training configuration, split or source-code fingerprint differs from saved run')
    model = make_model(cfg).to(device)
    model.load_state_dict(load_torch(run / 'best_model.pt', device))
    ds = Dataset(data, cfg)
    return evaluate(model, ds, splits['val' if partition == 'validation' else partition], device, Path(output) if output else run, partition, measure_throughput)
