"""
Checks the fast scanner engine against a slow, bar-by-bar copy of the Pine script
(same order of operations as the indicator), on random price data.

  python test_scanner.py
"""
import math

import numpy as np
import pandas as pd

import scanner as S

P = S.PARAMS


def make_series(seed, n=1500):
    rng = np.random.default_rng(seed)
    vol = 0.006 + 0.012 * np.abs(np.sin(np.linspace(0, 12, n))) + rng.uniform(0, 0.004, n)
    ret = rng.normal(0.0004, 1, n) * vol
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
    # quiet "base" stretches followed by strong candles
    for i in rng.integers(60, n - 5, 80):
        k = rng.integers(1, 5)
        for j in range(k):
            close[i + j] = open_[i + j] * (1 + rng.normal(0, 0.0007))
        close[i + k] = open_[i + k] * (1 + rng.choice([-1, 1]) * rng.uniform(0.02, 0.05))
    hi = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, n))
    lo = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, n))
    v = rng.uniform(1e5, 5e5, n)
    return open_, hi, lo, close, v


def pine_reference(o, h, l, c, v, ema_len, warm):
    """Bar-by-bar port of the indicator. Returns (zones, wins/losses)."""
    n = len(c)
    # indicators computed the way TradingView does
    tr = np.zeros(n)
    atr = np.full(n, np.nan)
    for i in range(n):
        tr[i] = h[i] - l[i] if i == 0 else max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    for i in range(13, n):
        atr[i] = tr[:14].mean() if i == 13 else (atr[i - 1] * 13 + tr[i]) / 14
    ema = np.zeros(n)
    a = 2 / (ema_len + 1)
    for i in range(n):
        ema[i] = c[i] if i == 0 else a * c[i] + (1 - a) * ema[i - 1]
    vol_avg = [np.nan if i < 19 else v[i - 19:i + 1].mean() for i in range(n)]

    def at(arr, i, k=0):
        return arr[i - k] if i - k >= 0 else math.nan

    zones, wins, losses = [], {True: 0, False: 0}, {True: 0, False: 0}
    live = []   # dicts: demand, top, bot, state, score, t
    for i in range(n):
        rng_ = h[i] - l[i]
        body = abs(c[i] - o[i])
        # ---- update existing zones (runs first on each bar) ----
        for z in list(live):
            entered = False
            if z["state"] == 0 and ((l[i] <= z["top"]) if z["demand"] else (h[i] >= z["bot"])):
                z["state"] = 1
                entered = True
            if z["state"] == 1:
                g = z["top"] - z["bot"]
                stop = (l[i] < z["bot"]) if z["demand"] else (h[i] > z["top"])
                tgt = (not entered) and ((h[i] >= z["top"] + P["rr"] * g) if z["demand"]
                                         else (l[i] <= z["bot"] - P["rr"] * g))
                if stop:
                    z["state"] = 2
                    losses[z["demand"]] += 1
                elif tgt:
                    z["state"] = 2
                    wins[z["demand"]] += 1
            broken = (c[i] < z["bot"]) if z["demand"] else (c[i] > z["top"])
            if broken:
                z["broken"] = i
                live.remove(z)
        # ---- detection ----
        def is_base(k):
            j = i - k
            if j < 0:
                return False
            r = h[j] - l[j]
            b = abs(c[j] - o[j])
            return r <= 0 or (b <= P["basePct"] * r and r <= 1.2 * atr[j])

        nb = 0
        for k in range(1, P["maxBase"] + 1):
            if is_base(k):
                nb += 1
            else:
                break
        a1 = at(atr, i, 1)
        strong = (rng_ >= P["legAtr"] * a1) and (body >= P["legBody"] * rng_)
        if not (nb > 0 and i > warm and strong):
            continue
        bh = max(h[i - k] for k in range(1, nb + 1))
        bl = min(l[i - k] for k in range(1, nb + 1))
        bth = max(max(o[i - k], c[i - k]) for k in range(1, nb + 1))
        btl = min(min(o[i - k], c[i - k]) for k in range(1, nb + 1))
        hh1 = max(h[i - k] for k in range(1, P["bosLen"] + 1)) if i >= P["bosLen"] else math.nan
        ll1 = min(l[i - k] for k in range(1, P["bosLen"] + 1)) if i >= P["bosLen"] else math.nan
        up = c[i] > o[i] and c[i] > bh and c[i] > hh1
        dn = c[i] < o[i] and c[i] < bl and c[i] < ll1
        e5 = at(ema, i, 5)
        up = up and c[i] > ema[i] and ema[i] > e5
        dn = dn and c[i] < ema[i] and ema[i] < e5
        if not (up or dn):
            continue
        top = bth if up else max(bh, h[i])
        bot = min(bl, l[i]) if up else btl
        hgt = top - bot
        s1 = min(35.0, 35.0 * (rng_ / a1) / 2.5)
        s2 = 25.0 if nb <= 2 else (18.0 if nb <= 4 else 10.0)
        s4 = 20.0 * body / rng_
        score = int(math.floor(s1 + s2 + 10.0 + s4 + 0.5))
        overlap = any(z["demand"] == up and top >= z["bot"] and bot <= z["top"] for z in live)
        if hgt > 0 and hgt <= P["maxWidth"] * a1 and score >= P["minScore"] and not overlap:
            z = dict(demand=bool(up), top=top, bot=bot, state=0, score=score, t=i, broken=None, evicted=False)
            zones.append(z)
            live.append(z)
            if len(live) > P["maxZones"]:
                live.pop(0)["evicted"] = True
    return zones, wins, losses


def compare(seed):
    o, h, l, c, v = make_series(seed)
    ref, rw, rl = pine_reference(o, h, l, c, v, 50, 50)
    fast = S.detect_zones(o, h, l, c, v, 50, 50)
    S.evaluate(fast, h, l, len(c) - 1)
    assert len(ref) == len(fast), f"seed {seed}: zone count {len(ref)} vs {len(fast)}"
    for a, b in zip(ref, fast):
        assert (a["t"], a["demand"], a["score"]) == (b.t, b.demand, b.score), (seed, a, b.t)
        assert abs(a["top"] - b.top) < 1e-9 and abs(a["bot"] - b.bot) < 1e-9
        ref_broken = a["broken"] if a["broken"] is not None else S.INF
        if not a["evicted"]:
            assert ref_broken == b.broken_at, (seed, a["t"], ref_broken, b.broken_at)
    fw = {True: 0, False: 0}
    fl = {True: 0, False: 0}
    for z in fast:
        if z.result == "win":
            fw[z.demand] += 1
        elif z.result == "loss":
            fl[z.demand] += 1
    assert (rw, rl) == (fw, fl), f"seed {seed}: scoreboard {rw, rl} vs {fw, fl}"
    return len(ref), sum(rw.values()) + sum(rl.values())


def test_resample_and_classify():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    df = pd.DataFrame(dict(Open=1.0, High=2.0, Low=0.5, Close=1.5, Volume=10.0), index=idx)
    df.iloc[3, df.columns.get_loc("High")] = 9.0
    ist = S.IST
    # run on the first weekday after March ends: monthly bar is complete
    now = pd.Timestamp("2024-04-01 18:30", tz=ist).to_pydatetime()
    m, ph, pl = S.to_timeframe(df, "M", now)
    assert ph is None and len(m) == 3 and m["High"].iloc[0] == 9.0 and m["Volume"].iloc[0] == 10.0 * 23
    # mid-month: the March bar is still open and must be held back
    now = pd.Timestamp("2024-03-20 18:30", tz=ist).to_pydatetime()
    m, ph, pl = S.to_timeframe(df.loc[:"2024-03-20"], "M", now)
    assert ph == 2.0 and len(m) == 2
    z = S.Zone(True, 0, 1, 110.0, 100.0, 70, S.INF)
    assert S.classify(z, 105, 3) == ("AT ZONE", 0.0)
    assert S.classify(z, 112, 3)[0] == "NEAR" and S.classify(z, 130, 3)[0] == "FAR"
    assert S.classify(z, 99, 3) is None
    zs = S.Zone(False, 0, 1, 200.0, 190.0, 70, S.INF)
    assert S.classify(zs, 195, 3)[0] == "AT ZONE" and S.classify(zs, 187, 3)[0] == "NEAR"
    assert S.classify(zs, 201, 3) is None


if __name__ == "__main__":
    tot_z = tot_t = 0
    for seed in range(1, 13):
        z, t = compare(seed)
        tot_z += z
        tot_t += t
    print(f"engine matches the bar-by-bar reference on 12 random series "
          f"({tot_z} zones, {tot_t} resolved tests)")
    test_resample_and_classify()
    print("resample + classify checks passed")
