"""
utils/early_stopping.py
Early Stopping
"""

class EarlyStopping:
    """Stop training when validation loss stops improving"""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False
    
    def step(self, val_loss: float) -> bool:
        """Update early stopping state"""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop