"""
Feed-forward artificial neural network for rate-coded tactile inputs.
"""
from torch import nn

class ANN(nn.Module):
    """Two-hidden-layer ReLU classifier for individual rate vectors."""

    def __init__(self, width):
        """Initialize two hidden layers and the 21-class output layer."""
        super().__init__()
        self.fc1 = nn.Linear(9, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, 21)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, x, lengths=None, instrument=False):
        """Return logits for each rate window and no spike-activity counts."""
        return (self.fc3(self.relu2(self.fc2(self.relu1(self.fc1(x))))), None)
