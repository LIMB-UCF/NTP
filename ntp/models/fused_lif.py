"""Execute the fixed original LIF dynamics and ATan surrogate recurrence with runtime-shaped Triton kernels."""
import math
import torch
try:
    import triton
except ImportError:
    triton = None

if triton is not None:
    import triton.language as tl

    @triton.jit(do_not_specialize=['N', 'T'])
    def runtime_forward(C, S, M, N, T, CONSTANT: tl.constexpr, BLOCK: tl.constexpr):
        """Simulate delayed-reset LIF neurons without specializing on sequence dimensions."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        u = tl.full((BLOCK,), 0, tl.float32)
        for t in range(T):
            current = tl.load(C + (i if CONSTANT else t * N + i), valid, other=0)
            reset = (u > 1.0).to(tl.float32)
            u = (0.95 * u + current) - reset
            s = (u > 1.0).to(tl.float32)
            tl.store(S + t * N + i, s, valid)
            tl.store(M + t * N + i, u, valid)

    @triton.jit(do_not_specialize=['N', 'T'])
    def runtime_backward(G, M, D, N, T, CONSTANT: tl.constexpr, BLOCK: tl.constexpr):
        """Apply the complete reverse ATan surrogate recurrence with detached reset."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        carry = tl.full((BLOCK,), 0, tl.float32)
        total = tl.full((BLOCK,), 0, tl.float32)
        for k in range(T):
            t = T - 1 - k
            u = tl.load(M + t * N + i, valid, other=0)
            grad = tl.load(G + t * N + i, valid, other=0)
            z = 3.141592653589793 * (u - 1.0)
            local = grad * tl.div_rn(1.0, 1.0 + z * z)
            carry = local + 0.95 * carry
            if CONSTANT:
                total = total + carry
            else:
                tl.store(D + t * N + i, carry, valid)
        if CONSTANT:
            tl.store(D + i, total, valid)


class RuntimeLIF(torch.autograd.Function):
    """Expose the shape-generalized fixed-parameter LIF kernel to PyTorch autograd."""

    @staticmethod
    def forward(ctx, current, steps, constant):
        """Return spike trains and save membrane trajectories for backward propagation."""
        if triton is None or not current.is_cuda or current.dtype != torch.float32:
            raise RuntimeError('Runtime LIF requires Triton and CUDA float32 tensors')
        current = current.contiguous()
        shape = (steps, *current.shape) if constant else tuple(current.shape)
        n = math.prod(shape[1:])
        if steps != shape[0] or n * steps >= 2**31:
            raise ValueError('Invalid sequence length or 32-bit kernel indexing limit exceeded')
        s = torch.empty(shape, device=current.device, dtype=current.dtype)
        m = torch.empty_like(s)
        with torch.cuda.device(current.device):
            runtime_forward[(triton.cdiv(n, 128),)](current, s, m, n, steps, constant, 128,
                                                   num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(m)
        ctx.constant = constant
        return s

    @staticmethod
    def backward(ctx, grad):
        """Differentiate all timesteps, accumulating repeated constant-current gradients when needed."""
        m, = ctx.saved_tensors
        n = math.prod(m.shape[1:])
        grad = grad.contiguous()
        result = torch.empty_like(m[0]) if ctx.constant else torch.empty_like(m)
        with torch.cuda.device(grad.device):
            runtime_backward[(triton.cdiv(n, 128),)](grad, m, result, n, m.shape[0], ctx.constant, 128,
                                                    num_warps=4, enable_fp_fusion=False)
        return result, None, None

def require_fused(device):
    """Reject unsupported fused execution rather than silently selecting a different backend."""
    if torch.device(device).type != 'cuda' or not torch.cuda.is_available() or triton is None:
        raise RuntimeError('Fused LIF requires CUDA and a PyTorch-compatible Triton installation; explicitly select reference for CPU execution')

def fused_scan(current, steps, constant=False):
    """Return the full spike sequence with untruncated surrogate-gradient backpropagation."""
    require_fused(current.device)
    return RuntimeLIF.apply(current, steps, constant)
