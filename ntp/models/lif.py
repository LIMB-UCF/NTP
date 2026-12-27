"""Original three linear/LIF layers. Preserve snnTorch defaults, including delayed reset."""
import torch
from torch import nn
import snntorch as snn

class LIFStack(nn.Module):
    """Shared three-layer linear and leaky integrate-and-fire network."""

    def __init__(self, width, backend='reference'):
        """Initialize linear transformations and LIF neurons with the original membrane decay."""
        super().__init__()
        self.width = width
        self.backend = backend
        self.fc1 = nn.Linear(9, width)
        self.lif1 = snn.Leaky(beta=0.95)
        self.fc2 = nn.Linear(width, width)
        self.lif2 = snn.Leaky(beta=0.95)
        self.fc3 = nn.Linear(width, 21)
        self.lif3 = snn.Leaky(beta=0.95)
        self.register_load_state_dict_post_hook(self.check_loaded_backend)
        self.validate_backend()

    def reset(self):
        """Return initialized membrane states for all three spiking layers."""
        return (self.lif1.init_leaky(), self.lif2.init_leaky(), self.lif3.init_leaky())

    def step(self, cur1, mem):
        """Advance the three spiking layers one timestep and return spikes and membrane states."""
        s1, m1 = self.lif1(cur1, mem[0])
        s2, m2 = self.lif2(self.fc2(s1), mem[1])
        s3, m3 = self.lif3(self.fc3(s2), mem[2])
        return ((s1, s2, s3), (m1, m2, m3))

    def check_loaded_backend(self, module, incompatible_keys):
        """Recheck fixed neuron parameters after loading a state dictionary."""
        self.validate_backend()

    def validate_backend(self):
        """Verify that the fused backend's fixed neuron parameters match the model's state."""
        if self.backend != 'fused':
            return
        for lif in (self.lif1, self.lif2, self.lif3):
            if not torch.allclose(lif.beta.detach(), torch.full_like(lif.beta, 0.95), rtol=0, atol=0) or not torch.all(lif.threshold.detach() == 1) or (not torch.all(lif.graded_spikes_factor.detach() == 1)) or (lif.reset_mechanism != 'subtract') or (not lif.reset_delay) or (not torch.all(lif.reset_mechanism_val.detach() == 0)):
                raise ValueError('Fused LIF supports only the validated fixed beta, threshold, spike scale and delayed subtraction reset')

    def scan(self, lif, current, steps, constant=False):
        """Simulate a whole neuron layer using the explicitly selected sequence backend."""
        if self.backend == 'fused':
            from .fused_lif import fused_scan
            return fused_scan(current, steps, constant)
        mem = lif.init_leaky()
        sequence = (current for _ in range(steps)) if constant else current.unbind(0)
        spikes = []
        for value in sequence:
            spike, mem = lif(value, mem)
            spikes.append(spike)
        return torch.stack(spikes)

    def layer_sequences(self, x, steps, rate=False):
        """Compute all three spike sequences with layer-wise linear projections and persistent membrane states."""
        a = self.scan(self.lif1, self.fc1(x), steps, rate)
        b = self.scan(self.lif2, self.fc2(a), steps)
        c = self.scan(self.lif3, self.fc3(b), steps)
        return (a, b, c)
