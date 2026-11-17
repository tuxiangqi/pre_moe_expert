"""Early stopping on validation Decode Recall@8 (larger is better)."""
import math


class EarlyStopping:
    def __init__(self, training):
        cfg = training.get('early_stopping', {})
        self.enabled = cfg.get('enabled', False)
        self.patience = cfg.get('patience', 5)
        self.min_delta = cfg.get('min_delta', 0.0001)
        if not isinstance(self.patience, int) or isinstance(self.patience, bool) or self.patience < 1:
            raise ValueError('early_stopping.patience must be a positive integer')
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError('early_stopping.min_delta must be finite and nonnegative')
        self.reference = float('-inf')
        self.bad_epochs = 0
        self.stopped = False

    def update(self, score):
        if not math.isfinite(score):
            raise ValueError('Validation Decode Recall@8 must be finite')
        if self.stopped: return True
        if score > self.reference + self.min_delta:
            self.reference = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        self.stopped = self.enabled and self.bad_epochs >= self.patience
        return self.stopped

    def state_dict(self):
        return dict(reference=self.reference, bad_epochs=self.bad_epochs, stopped=self.stopped)

    def load_state_dict(self, state):
        self.reference = state['reference']
        self.bad_epochs = state['bad_epochs']
        self.stopped = state['stopped']
