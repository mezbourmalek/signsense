
"""Stable recognition: one gesture = one accepted word.

Life cycle
----------
  ARMED / ANALYZING : predictions are voted on. A word is accepted when it wins
                      `n_agree` confident votes (see update()).
  LOCKED            : a word was accepted. Every further prediction is ignored
                      for as long as hands are seen. The accepted word stays.
  RE-ARM            : only after NO hand has been seen for `release_seconds`
                      continuously (see tick()). A one-frame MediaPipe dropout
                      therefore never unlocks anything.

The app must call tick(hands_present) on EVERY camera frame and
update(word, conf) only when the model was run.
"""

import time
from collections import Counter, deque


class Smoother:

    def __init__(self, n_agree=5, threshold=0.7, release_seconds=0.8,
                 tolerance=0, clock=time.monotonic):
        """
        n_agree         : number of confident, identical predictions required.
        threshold       : minimum model confidence for a prediction to count as a vote.
        release_seconds : continuous time without any hand before re-arming.
        tolerance       : outlier predictions tolerated inside the voting window
                          (window = n_agree + tolerance, 0 = strictly consecutive).
        clock           : injectable time source (used by the tests).
        """
        self.n_agree = n_agree
        self.threshold = threshold
        self.release_seconds = release_seconds
        self.clock = clock
        self.recent = deque(maxlen=n_agree + tolerance)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        """Hard reset (manual 'r' key)."""
        self._rearm()
        self._absent_since = None

    def _rearm(self):
        self.recent.clear()
        self.locked = False
        self.word = None      # accepted word while locked
        self.conf = 0.0       # mean confidence of the winning votes

    # ------------------------------------------------------------------ hands
    def tick(self, hands_present):
        """Call once per camera frame with the RAW detection of the current frame.

        Returns True when the hands have been gone long enough to re-arm
        (the app then clears its frame buffer so no frame of the previous sign remains).
        """
        now = self.clock()
        if hands_present:
            self._absent_since = None
            return False
        if self._absent_since is None:
            self._absent_since = now
        gone_long_enough = (now - self._absent_since) >= self.release_seconds
        if gone_long_enough and (self.locked or self.recent):
            self._rearm()
            return True
        return False

    # ------------------------------------------------------------- predictions
    def update(self, word, conf):
        """Feed one model prediction. Returns the word once when accepted, else None."""
        if self.locked:
            return None

        self.recent.append((word, conf) if conf >= self.threshold else None)

        if len(self.recent) < self.n_agree:
            return None
        votes = Counter(e[0] for e in self.recent if e is not None)
        if not votes:
            return None
        best, count = votes.most_common(1)[0]
        if count < self.n_agree:
            return None
        # the newest prediction must agree too (no acceptance of a sign that just ended)
        last = self.recent[-1]
        if last is None or last[0] != best:
            return None

        confs = [e[1] for e in self.recent if e is not None and e[0] == best]
        self.locked = True
        self.word = best
        self.conf = sum(confs) / len(confs)
        self.recent.clear()
        return best