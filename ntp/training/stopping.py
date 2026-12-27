"""
Validation-based checkpoint selection and early-stopping logic.
"""
from dataclasses import dataclass

@dataclass
class Stopper:
    """Track the best validation checkpoint and consecutive epochs without accuracy improvement."""
    best_accuracy: float = -1.0
    best_loss: float = float('inf')
    best_epoch: int = 0
    stale: int = 0

    def update(self, accuracy, loss, epoch):
        """Update stopping statistics and indicate whether to save the accuracy-best, loss-tiebroken checkpoint."""
        improved = accuracy > self.best_accuracy
        save = improved or (accuracy == self.best_accuracy and loss < self.best_loss)
        self.stale = 0 if improved else self.stale + 1
        if save:
            self.best_accuracy = accuracy
            self.best_loss = loss
            self.best_epoch = epoch
        return save

    def reason(self, epoch, cfg):
        """Return the stopping reason when the maximum epoch or patience criterion is met."""
        if epoch >= cfg.max_epochs:
            return 'max_epochs'
        if epoch >= cfg.min_epochs and self.stale >= cfg.early_stopping_patience:
            return 'validation_accuracy_plateau'
        return None
