"""
Construct classifiers from resolved experiment configurations.
"""

def make_model(cfg):
    """Instantiate the classifier specified by a resolved configuration."""
    if cfg.model=='snn':
        from .snn import RateSNN
        return RateSNN(cfg.hidden_width,cfg.window_ms,cfg.precompute_input,cfg.spiking_backend)
    if cfg.model=='tsnn':
        from .tsnn import TemporalSNN
        return TemporalSNN(cfg.hidden_width,cfg.precompute_input,cfg.spiking_backend)
    if cfg.model=='ann':
        from .ann import ANN
        return ANN(cfg.hidden_width)
    if cfg.model=='gru':
        from .gru import GRU
        return GRU(cfg.hidden_width,cfg.gru_readout)
    raise ValueError(cfg.model)
