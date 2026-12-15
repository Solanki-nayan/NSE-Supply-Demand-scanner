"""Checks the pattern rules on hand-made candles and that history tests do not look ahead.

  python test_ta_scanner.py
"""
import numpy as np

import ta_scanner as T


def build(prior_step, tail):
    """20 candles trending by prior_step per candle, then the given (o, h, l, c) candles."""
    rows, price = [], 200.0
    for _ in range(20):
        nxt = price + prior_step
        rows.append((price, max(price, nxt) + 0.5, min(price, nxt) - 0.5, nxt))
        price = nxt
    rows += [tuple(price + x for x in candle) for candle in tail]
    o, h, l, c = (np.array(col, dtype=float) for col in zip(*rows))
    return T.prepare(o, h, l, c, np.full(len(c), 1000.0), "D")


def names(a):
    return {s[2] for s in T.candle_patterns(a) if s[0] == a["n"] - 1}


def test_patterns():
    # candles are (open, high, low, close) relative to the last close before them
    cases = {
        "Hammer": (-2, [(-3, -1.9, -9, -2)]),
        "Hanging man": (2, [(3, 4.1, -3, 4)]),
        "Shooting star": (2, [(3, 9, 1.9, 2)]),
        "Bullish marubozu": (0.0, [(0, 8, 0, 8)]),
        "Bearish marubozu": (0.0, [(0, 0, -8, -8)]),
        "Bullish engulfing": (-2, [(-1, 0, -7, -6), (-7, 2, -8, 1)]),
        "Bearish engulfing": (2, [(1, 7, 0, 6), (7, 8, -2, -1)]),
        "Piercing": (-2, [(-1, 0, -11, -10), (-11, -3, -12, -4)]),
        "Dark cloud cover": (2, [(1, 11, 0, 10), (11, 12, 3, 4)]),
        "Bullish harami": (-2, [(-1, 0, -11, -10), (-8, -4, -9, -5)]),
        "Bearish harami": (2, [(1, 11, 0, 10), (8, 9, 4, 5)]),
        "Morning star": (-2, [(-1, 0, -11, -10), (-12, -11, -14, -12.2), (-11, 2, -11.5, 1)]),
        "Evening star": (2, [(1, 11, 0, 10), (12, 14, 11, 12.2), (11, 11.5, -2, -1)]),
    }
    for name, (step, tail) in cases.items():
        assert name in names(build(step, tail)), (name, names(build(step, tail)))
    assert "Hammer" not in names(build(2, [(3, 4.1, -3, 4)]))          # needs a downtrend


def random_series(seed, n=900):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.018, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.006, n))
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.012, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.012, n))
    return o, h, l, c, rng.uniform(1e5, 5e5, n)


def test_no_lookahead():
    checked = 0
    for seed in range(6):
        data = random_series(seed)
        full = T.prepare(*data, "D")
        sigs = T.candle_patterns(full) + T.dow_signals(full)
        for sig in [s for s in sigs if s[0] >= 260][:40]:
            t = sig[0]
            cut = T.prepare(*(x[:t + 1] for x in data), "D")
            assert sig in T.candle_patterns(cut) + T.dow_signals(cut), (seed, sig)
            x, y = T.checklist(full, sig, data[3][t]), T.checklist(cut, sig, data[3][t])
            if x is not None:
                for key in ("stop", "target", "grade", "score", "formation"):
                    assert x[key] == y[key], (seed, t, key, x[key], y[key])
            checked += 1
    assert checked > 50
    print(f"no look-ahead on {checked} signals")


def test_spacing():
    assert T.spaced([1, 2, 3, 20, 21, 40], 10) == 3


if __name__ == "__main__":
    test_patterns()
    test_spacing()
    test_no_lookahead()
    print("all checks passed")
