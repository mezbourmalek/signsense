"""Accept a word only after several consecutive agreeing, confident predictions."""
import time
from collections import deque


class Smoother:
    def __init__(self, n_agree=5, threshold=0.7, cooldown=1.5):
        self.recent = deque(maxlen=n_agree)
        self.threshold = threshold
        self.cooldown = cooldown
        self.last_accept = 0.0

    def reset(self):
        self.recent.clear()

    def update(self, word, conf):
        """Feed one prediction. Returns the word if accepted, else None."""
        self.recent.append(word if conf >= self.threshold else None)

        full = len(self.recent) == self.recent.maxlen
        agree = full and self.recent[0] is not None and len(set(self.recent)) == 1
        in_cooldown = (time.time() - self.last_accept) <= self.cooldown

        if agree and not in_cooldown:
            self.last_accept = time.time()
            self.recent.clear()
            return word
        return None
