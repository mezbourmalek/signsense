
"""Accept one word per gesture after several consecutive
confident predictions.

A new gesture can be accepted only after the hands disappear
and the application calls reset().
"""

import time
from collections import deque


class Smoother:

    def __init__(self, n_agree=5, threshold=0.7, cooldown=1.5):

        self.recent = deque(maxlen=n_agree)
        self.threshold = threshold
        self.cooldown = cooldown

        self.last_accept = 0.0

        # Prevent repeated acceptance during the same gesture
        self.locked = False

    def reset(self):
        """Re-arm recognition when no hand is detected."""

        self.recent.clear()
        self.locked = False
        self.last_accept = 0.0

    def update(self, word, conf):
        """
        Feed one prediction.

        Returns:
            word: if accepted
            None: if not accepted or already locked
        """

        # Already accepted a sign during this gesture
        if self.locked:
            return None

        # Ignore predictions below the confidence threshold
        if conf >= self.threshold:
            self.recent.append(word)
        else:
            self.recent.append(None)

        # Need a complete window of predictions
        full = len(self.recent) == self.recent.maxlen

        # All predictions must agree and be confident
        agree = (
            full
            and self.recent[0] is not None
            and len(set(self.recent)) == 1
        )

        # Respect cooldown
        in_cooldown = (
            time.time() - self.last_accept
        ) <= self.cooldown

        if agree and not in_cooldown:

            self.last_accept = time.time()

            # Lock until the next gesture
            self.locked = True

            self.recent.clear()

            return word

        return None
