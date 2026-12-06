"""Scenario tests for smoothing.Smoother (no camera, no model needed).

Simulates the app loop at 30 fps with a model call every 2 frames.
Run:  python test_smoothing.py
"""
import random

from smoothing import Smoother

FPS, PREDICT_EVERY = 30, 2


class Sim:
    def __init__(self, **kw):
        self.t = 0.0
        self.n = 0
        self.s = Smoother(clock=lambda: self.t, **kw)
        self.accepted = []
        self.shown = []          # word displayed at each frame while locked

    def run(self, seconds, hands=True, pred=None):
        """pred: function(frame_index) -> (word, conf), or None."""
        for _ in range(int(seconds * FPS)):
            self.t += 1 / FPS
            self.n += 1
            self.s.tick(hands)
            if hands and pred and not self.s.locked and self.n % PREDICT_EVERY == 0:
                w = self.s.update(*pred(self.n))
                if w:
                    self.accepted.append(w)
            if self.s.locked:
                self.shown.append(self.s.word)


def steady(word, conf=0.95):
    return lambda i: (word, conf)


def noisy(word, other, p=0.2):
    rnd = random.Random(1)
    return lambda i: (other, 0.9) if rnd.random() < p else (word, 0.9)


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    assert cond, name


def test_hold_10s():
    s = Sim(); s.run(10, pred=steady("hello"))
    check("Hold HELLO 10 s -> one recognition", s.accepted == ["hello"])


def test_motion_noise():
    s = Sim(); s.run(1, pred=steady("hello")); s.run(8, pred=noisy("hello", "where", 0.4))
    check("Movement during HELLO -> HELLO stays displayed, no extra accept",
          s.accepted == ["hello"] and set(s.shown) == {"hello"})


def test_dropout_one_frame():
    s = Sim()
    s.run(2, pred=steady("hello")); s.run(1 / FPS, hands=False); s.run(2, pred=steady("hello"))
    check("MediaPipe loses hand 1 frame -> no unlock", s.accepted == ["hello"] and s.s.locked)


def test_dropout_short_burst():
    s = Sim()
    s.run(2, pred=steady("hello")); s.run(0.5, hands=False); s.run(2, pred=steady("hello"))
    check("0.5 s dropout (< release delay) -> no unlock, no duplicate",
          s.accepted == ["hello"] and s.s.locked)


def test_remove_hands_rearm():
    s = Sim(release_seconds=0.8)
    s.run(2, pred=steady("hello"))
    s.run(0.7, hands=False); still_locked = s.s.locked
    s.run(0.2, hands=False); rearmed = not s.s.locked
    check("Remove hands -> still locked before delay, re-armed after", still_locked and rearmed)


def test_hello_then_go():
    s = Sim()
    s.run(3, pred=steady("hello")); s.run(1.2, hands=False); s.run(3, pred=steady("go"))
    check("HELLO, remove hands, GO -> two distinct recognitions", s.accepted == ["hello", "go"])


def test_uncertain():
    s = Sim(); s.run(6, pred=steady("hello", 0.5))
    cycle = ["hello", "go", "yes"]
    s.run(6, pred=lambda i: (cycle[(i // 2) % 3], 0.9))   # model keeps hesitating between words
    check("Uncertain sign -> nothing accepted", s.accepted == [] and not s.s.locked)


def test_no_early_switch_when_locked():
    s = Sim(); s.run(1, pred=steady("hello")); s.run(3, pred=steady("go", 0.99))
    check("Confident other word while locked -> ignored", s.accepted == ["hello"] and set(s.shown) == {"hello"})


def test_tolerance():
    seq = iter(["hello", "hello", "go", "hello", "hello", "hello"] * 3)
    s = Sim(tolerance=1); s.run(2, pred=lambda i: (next(seq), 0.9))
    check("tolerance=1 absorbs a single outlier", s.accepted == ["hello"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("All scenarios OK")