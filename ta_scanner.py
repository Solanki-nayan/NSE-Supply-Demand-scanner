#!/usr/bin/env python3
"""
Varsity Module 2 (Technical Analysis) scanner for NSE stocks.

Lives next to scanner.py and reuses its stock list, download, resampling and Telegram code.

  python ta_scanner.py                          full scan -> results/ta_latest.csv and docs/ta.html
  python ta_scanner.py --dump INFY --tf D       show recent signals for one stock with every check
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import scanner as S

# ============================== CONFIG ==============================
MIN_RRR = 1.5          # checklist: reward to risk
SR_NEAR_STOP = 0.04    # checklist: S&R within 4% of the stoploss
SR_TOUCHES = 3         # price action zones needed for a support / resistance
VOL_DAYS = 10          # volume must beat the average of the previous 10 candles
TREND_BARS = 10        # candles used to judge the prior trend

# rmin/rmax : allowed signal candle range %   shadow: marubozu shadow tolerance %
# trend     : min % move that counts as a prior trend
# look      : candles used for S&R             piv: swing strength     gap: min candles between touches
# tol       : width of an S&R band             ema: primary trend      rng/pole: range width and flag pole
TF = {
    "D": dict(rmin=1, rmax=10, shadow=0.3, trend=0.03, look=250, piv=5, gap=10, tol=0.015, ema=200, rng=0.15, pole=0.15),
    "W": dict(rmin=2, rmax=20, shadow=0.6, trend=0.06, look=156, piv=4, gap=4,  tol=0.025, ema=50,  rng=0.25, pole=0.25),
    "M": dict(rmin=4, rmax=35, shadow=1.0, trend=0.10, look=120, piv=3, gap=3,  tol=0.04,  ema=50,  rng=0.40, pole=0.40),
    "Q": dict(rmin=6, rmax=60, shadow=1.5, trend=0.15, look=80,  piv=2, gap=2,  tol=0.06,  ema=20,  rng=0.60, pole=0.60),
}
MIN_BARS = 40
RANGE_BARS = 40


# ============================ PREPARATION ===========================
def prepare(o, h, l, c, v, tf):
    cfg = TF[tf]
    s = pd.Series(c)
    a = dict(o=o, h=h, l=l, c=c, v=v, cfg=cfg, n=len(c))
    a["vavg"] = pd.Series(v).rolling(VOL_DAYS).mean().shift(1).to_numpy()
    a["ema"] = s.ewm(span=cfg["ema"], adjust=False).mean().to_numpy()
    d = np.diff(c, prepend=c[:1])
    up, dn = S.rma(np.maximum(d, 0), 14), S.rma(np.maximum(-d, 0), 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        a["rsi"] = 100 - 100 / (1 + up / dn)
    macd = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
    a["macd"], a["sig"] = macd.to_numpy(), macd.rolling(9).mean().to_numpy()
    w = 2 * cfg["piv"] + 1
    a["ph"] = np.flatnonzero(h == pd.Series(h).rolling(w, center=True).max().to_numpy())
    a["pl"] = np.flatnonzero(l == pd.Series(l).rolling(w, center=True).min().to_numpy())
    return a


# ============================= PATTERNS =============================
def candle_patterns(a):
    """[(bar, side, name, candles)] for every candlestick pattern in the module."""
    o, h, l, c, n, cfg = a["o"], a["h"], a["l"], a["c"], a["n"], a["cfg"]
    body, rng = np.abs(c - o), h - l
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    green, red = c > o, c < o
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = rng / c * 100
        tradable = (pct >= cfg["rmin"]) & (pct <= cfg["rmax"])
        long_body = (body >= 0.5 * rng) & (body >= pd.Series(body).rolling(10).mean().shift(1).to_numpy())
    small = body <= 0.3 * rng                                    # doji / spinning top

    def back(x, k):
        out = np.roll(x, k)
        out[:k] = False if x.dtype == bool else np.nan
        return out

    o1, c1, h1, l1 = back(o, 1), back(c, 1), back(h, 1), back(l, 1)
    o2, c2 = back(o, 2), back(c, 2)
    red1, green1, long1, small1 = back(red, 1), back(green, 1), back(long_body, 1), back(small, 1)
    red2, green2, long2 = back(red, 2), back(green, 2), back(long_body, 2)
    body1 = back(body, 1)

    def prior_trend(k, direction):
        """Trend that existed before a k-candle pattern, with the pattern at its extreme."""
        out = np.zeros(n, dtype=bool)
        for t in range(TREND_BARS + k, n):
            s = t - k + 1
            move = c[s - 1] / c[s - 1 - TREND_BARS] - 1
            if direction < 0:
                out[t] = move <= -cfg["trend"] and l[s:t + 1].min() <= l[s - TREND_BARS:s].min()
            else:
                out[t] = move >= cfg["trend"] and h[s:t + 1].max() >= h[s - TREND_BARS:s].max()
        return out

    down1, up1 = prior_trend(1, -1), prior_trend(1, 1)
    down2, up2 = prior_trend(2, -1), prior_trend(2, 1)
    down3, up3 = prior_trend(3, -1), prior_trend(3, 1)
    tol = c * cfg["shadow"] / 100
    bald = (upper <= tol) & (lower <= tol) & (body >= 0.9 * rng)
    umbrella = (lower >= 2 * body) & (upper <= 0.1 * rng)
    star = (upper >= 2 * body) & (lower <= 0.1 * rng)
    with np.errstate(invalid="ignore"):
        bull_eng = red1 & green & (o <= c1) & (c >= o1) & (body > body1)
        bear_eng = green1 & red & (o >= c1) & (c <= o1) & (body > body1)
        piercing = red1 & green & long1 & (o <= c1) & (c >= (o1 + c1) / 2) & (c < o1)
        dark = green1 & red & long1 & (o >= c1) & (c <= (o1 + c1) / 2) & (c > o1)
        bull_har = red1 & long1 & green & (o > c1) & (c < o1)
        bear_har = green1 & long1 & red & (o < c1) & (c > o1)
        morning = red2 & long2 & small1 & (o1 < c2) & green & (o > c1) & (c > o2)
        evening = green2 & long2 & small1 & (o1 > c2) & red & (o < c1) & (c < o2)

    rules = [  # name, side, candles, mask  (longer patterns first)
        ("Morning star", 1, 3, morning & down3), ("Evening star", -1, 3, evening & up3),
        ("Bullish engulfing", 1, 2, bull_eng & down2), ("Bearish engulfing", -1, 2, bear_eng & up2),
        ("Piercing", 1, 2, piercing & down2), ("Dark cloud cover", -1, 2, dark & up2),
        ("Bullish harami", 1, 2, bull_har & down2), ("Bearish harami", -1, 2, bear_har & up2),
        ("Hammer", 1, 1, umbrella & down1), ("Hanging man", -1, 1, umbrella & up1),
        ("Shooting star", -1, 1, star & up1),
        ("Bullish marubozu", 1, 1, bald & green), ("Bearish marubozu", -1, 1, bald & red),
    ]
    seen, out = set(), []
    for name, side, k, mask in rules:
        for t in np.flatnonzero(mask & tradable):
            if (int(t), side) not in seen:
                seen.add((int(t), side))
                out.append((int(t), side, name, k))
    return out


def dow_signals(a):
    """Range breakout / breakdown and bullish flag."""
    o, h, l, c, v, n, cfg = a["o"], a["h"], a["l"], a["c"], a["v"], a["n"], a["cfg"]
    out = []
    if n <= RANGE_BARS:
        return out
    hi = pd.Series(h).rolling(RANGE_BARS).max().shift(1).to_numpy()
    lo = pd.Series(l).rolling(RANGE_BARS).min().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        loud = v > a["vavg"]
        narrow = (hi - lo) / lo <= cfg["rng"]
    for side, mask in ((1, narrow & loud & (c > hi)), (-1, narrow & loud & (c < lo))):
        for t in np.flatnonzero(mask):
            w = slice(t - RANGE_BARS, t)
            top = spaced(np.flatnonzero(h[w] >= hi[t] * (1 - cfg["tol"])), cfg["gap"])
            bot = spaced(np.flatnonzero(l[w] <= lo[t] * (1 + cfg["tol"])), cfg["gap"])
            if top >= 2 and bot >= 2:
                stop = min(hi[t], c[t] * 0.995) if side > 0 else max(lo[t], c[t] * 1.005)
                out.append((int(t), side, "Range breakout" if side > 0 else "Range breakdown", 1,
                            float(stop), float(c[t] + side * (hi[t] - lo[t]))))
    with np.errstate(invalid="ignore"):
        flag_days = np.flatnonzero(loud & (c > o))
    for t in flag_days:                                          # flag: sharp rally, 5-15 quiet candles, break out
        if t < 35:
            continue
        p = t - 15 + int(np.argmax(h[t - 15:t]))                 # pole top
        pause = t - 1 - p
        if not 5 <= pause <= 15 or p < 15:
            continue
        base = l[p - 15:p].min()
        low = l[p + 1:t].min()
        if (h[p] / base - 1 >= cfg["pole"] and h[p] - low <= 0.5 * (h[p] - base)
                and v[p + 1:t].mean() < v[p - 15:p + 1].mean() and c[t] > h[t - 3:t].max()):
            out.append((int(t), 1, "Flag breakout", 1, float(low), float(h[p]) if h[p] > c[t] else None))
    return out


# ================================ S&R ===============================
def spaced(idx, gap):
    """How many of these candle positions are at least `gap` apart."""
    count, last = 0, -10 ** 9
    for i in idx:
        if i - last >= gap:
            count, last = count + 1, i
    return count


def sr_levels(a, t, start):
    """Support / resistance bands known at candle t, built from swing points before the pattern."""
    cfg = a["cfg"]
    first, last = max(0, t - cfg["look"]), min(start - 1, t - cfg["piv"])
    pts = []
    for key, src in (("ph", a["h"]), ("pl", a["l"])):
        idx = a[key]
        for i in idx[np.searchsorted(idx, first):np.searchsorted(idx, last, "right")]:
            pts.append((float(src[i]), int(i)))
    pts.sort()
    levels, i = [], 0
    while i < len(pts):
        j = i
        while j < len(pts) and pts[j][0] <= pts[i][0] * (1 + cfg["tol"]):
            j += 1
        if spaced(sorted(p[1] for p in pts[i:j]), cfg["gap"]) >= SR_TOUCHES:
            levels.append(sum(p[0] for p in pts[i:j]) / (j - i))
            i = j
        else:
            i += 1
    return levels


def formation(a, t, start, side, extreme):
    """Double / triple bottom (long) or top (short) formed by this signal."""
    cfg = a["cfg"]
    idx, src = (a["pl"], a["l"]) if side > 0 else (a["ph"], a["h"])
    near = [int(i) for i in idx[(idx >= t - cfg["look"]) & (idx <= min(start - cfg["gap"], t - cfg["piv"]))]
            if abs(src[i] / extreme - 1) <= cfg["tol"]]
    k = spaced(near, cfg["gap"])
    name = "bottom" if side > 0 else "top"
    return f"Triple {name}" if k >= 2 else f"Double {name}" if k == 1 else ""


# ============================= CHECKLIST ============================
def checklist(a, sig, entry):
    """Apply the 6 point checklist to one signal at a given entry price. None = already stopped out."""
    t, side, name, k = sig[:4]
    o, h, l, c, v = a["o"], a["h"], a["l"], a["c"], a["v"]
    start = t - k + 1
    is_dow = len(sig) > 4
    stop = sig[4] if is_dow else float(l[start:t + 1].min() if side > 0 else h[start:t + 1].max())
    risk = side * (entry - stop)
    if risk <= 0:
        return None
    levels = sr_levels(a, t, start)
    anchor = float(l[start:t + 1].min() if side > 0 else h[start:t + 1].max())
    ref = stop if is_dow else anchor
    sr_hit = [x for x in levels if abs(x / ref - 1) <= SR_NEAR_STOP]
    if is_dow and sig[5] is not None:
        target = sig[5]
    else:
        ahead = [x for x in levels if side * (x - entry) > entry * 0.002]
        target = (min(ahead) if side > 0 else max(ahead)) if ahead else None
    rrr = None
    if target is not None and side * (target - entry) > 0:
        rrr = side * (target - entry) / risk
    vol = bool(a["vavg"][t] > 0 and v[t] > a["vavg"][t])
    up_trend = t >= 10 and c[t] > a["ema"][t] > a["ema"][t - 10]
    dn_trend = t >= 10 and c[t] < a["ema"][t] < a["ema"][t - 10]
    form = name if is_dow else formation(a, t, start, side, anchor)
    dow = bool(form) or bool(up_trend if side > 0 else dn_trend)
    macd_ok = side * (a["macd"][t] - a["sig"][t]) > 0
    rsi = a["rsi"][t]
    ind = bool(macd_ok or (rsi < 30 if side > 0 else rsi > 70))
    sr = bool(sr_hit)
    rr_ok = rrr is not None and rrr >= MIN_RRR
    grade = "A" if (sr and rr_ok and vol) else "B" if (sr and rr_ok) else "C"
    score = 1 + sr + vol + dow + ind + rr_ok
    return dict(stop=stop, target=target, rrr=rrr, sr=sr, vol=vol, dow=dow, ind=ind,
                formation="" if is_dow else form, rsi=float(rsi), score=int(score), grade=grade)


def backtest(a, signals):
    """History check of A/B grade signals: did price reach target before stop? No look-ahead."""
    res = {}
    h, l, c = a["h"], a["l"], a["c"]
    for sig in signals:
        t, side = sig[0], sig[1]
        if t < MIN_BARS or t >= a["n"] - 1:
            continue
        r = checklist(a, sig, float(c[t]))
        if r is None or r["grade"] == "C":
            continue
        stop_hit = l[t + 1:] <= r["stop"] if side > 0 else h[t + 1:] >= r["stop"]
        tgt_hit = h[t + 1:] >= r["target"] if side > 0 else l[t + 1:] <= r["target"]
        s, g = S.first_idx(stop_hit), S.first_idx(tgt_hit)
        if s < 0 and g < 0:
            continue                                             # still open
        win = g >= 0 and (s < 0 or g < s)                        # same candle counts as a loss
        row = res.setdefault(f"{side}|{r['grade']}", [0, 0, 0.0])
        row[0] += 1
        row[1] += int(win)
        row[2] += r["rrr"] if win else -1.0
    return res


def live_zone(a, tf, side, extreme):
    """True if your supply / demand indicator also has a live zone at the pattern's low / high."""
    cfg = S.TF[tf]
    zs = S.detect_zones(a["o"], a["h"], a["l"], a["c"], a["v"], cfg["ema"], cfg["warm"])
    last = a["n"] - 1
    return any(z.demand == (side > 0) and z.broken_at > last and z.evicted_at == S.INF
               and z.bot * 0.99 <= extreme <= z.top * 1.01 for z in zs)


def analyze(sym, raw, now):
    df = S.clean(raw)
    if len(df) < 60:
        return None
    px = float(df["Close"].iloc[-1])
    liq = float((df["Close"] * df["Volume"]).tail(S.LIQ_DAYS).median())
    out = dict(sym=sym, last_date=df.index[-1], price=px, liq=liq, rows=[], stats={})
    for tf in TF:
        bars, ph, pl = S.to_timeframe(df, tf, now)
        if len(bars) < MIN_BARS:
            continue
        a = prepare(*(bars[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "Volume")), tf)
        signals = candle_patterns(a) + dow_signals(a)
        for key, vals in backtest(a, signals).items():
            out["stats"][f"{tf}|{key}"] = vals
        last = a["n"] - 1
        for sig in signals:
            t, side, name, k = sig[:4]
            if t != last or t < MIN_BARS:
                continue
            r = checklist(a, sig, px)
            if r is None:
                continue
            if ph is not None and (pl <= r["stop"] if side > 0 else ph >= r["stop"]):
                continue                                         # stopped out inside the open candle
            extreme = float(a["l"][t - k + 1:t + 1].min() if side > 0 else a["h"][t - k + 1:t + 1].max())
            out["rows"].append(dict(
                symbol=sym, tf=tf, side="Buy" if side > 0 else "Sell", pattern=name,
                formation=r["formation"], grade=r["grade"], score=r["score"],
                entry=round(px, 2), stop=round(r["stop"], 2),
                target=None if r["target"] is None else round(r["target"], 2),
                rrr=None if r["rrr"] is None else round(r["rrr"], 2),
                sr=r["sr"], vol=r["vol"], dow=r["dow"], ind=r["ind"],
                zone=bool(live_zone(a, tf, side, extreme)), rsi=round(r["rsi"], 1),
                signal_date=str(bars.index[t].date()), price_date=str(df.index[-1].date()),
                link=S.tv_link(sym)))
    return out


# ============================= REPORTING ============================
def summarize(results):
    agg = {}
    for r in results:
        for key, vals in r["stats"].items():
            row = agg.setdefault(key, [0, 0, 0.0])
            for i in range(3):
                row[i] += vals[i]
    out = []
    for key in sorted(agg, key=lambda k: ("DWMQ".index(k[0]), k)):
        tf, side, grade = key.split("|")
        n, wins, total = agg[key]
        out.append(dict(tf=tf, side="Buy" if side == "1" else "Sell", grade=grade, trades=n,
                        win_rate=round(100 * wins / n, 1), avg_r=round(total / n, 2)))
    return out


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TA Checklist Scanner</title><style>
:root{--bg:#fff;--fg:#1c2330;--mut:#6b7585;--line:#e3e7ee;--card:#f6f8fb;--g:#0a8a4a;--r:#c8352e;--acc:#2456d6}
@media(prefers-color-scheme:dark){:root{--bg:#0f1319;--fg:#e6eaf0;--mut:#8b96a8;--line:#252d3a;--card:#171d27;--g:#3ccf84;--r:#ff6b63;--acc:#7ea2ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;padding:16px}
h1{font-size:20px;margin:0 0 4px}.mut{color:var(--mut)}.bar{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
select,input[type=search]{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:7px 10px;font:inherit}
.chk{display:flex;align-items:center;gap:6px}.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;min-width:1100px}th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:var(--card);cursor:pointer;user-select:none;font-weight:600}
a{color:var(--acc);text-decoration:none}.Buy{color:var(--g);font-weight:600}.Sell{color:var(--r);font-weight:600}
details{margin-top:10px}.stats{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px}
</style></head><body>
<h1>TA checklist scanner</h1><div class="mut" id="meta"></div>
<details><summary>Past results of A and B grade signals</summary><div class="stats" id="stats"></div></details>
<div class="bar"><input type="search" id="q" placeholder="Search symbol">
<select id="tf"><option value="">All timeframes</option><option value="D">Daily</option><option value="W">Weekly</option><option value="M">Monthly</option><option value="Q">Quarterly</option></select>
<select id="sd"><option value="">Buy + Sell</option><option>Buy</option><option>Sell</option></select>
<select id="gr"><option value="AB">Grade A + B</option><option value="A">Grade A only</option><option value="">All, including failed</option></select>
<select id="pt"><option value="">All patterns</option></select>
<label class="chk"><input type="checkbox" id="zn"> At supply/demand zone</label><span class="mut" id="cnt"></span></div>
<div class="wrap"><table><thead><tr id="hd"></tr></thead><tbody id="tb"></tbody></table></div>
<p class="mut">A = pattern, support/resistance, volume and reward:risk all pass. B = same but volume is low. C = fails support/resistance or reward:risk.
Indicators only change size: trade full if they confirm, smaller if not. A Sell on a stock without F&amp;O means exit or avoid, not a short to carry overnight.
Past results are a history check on today's stock list without costs, not a forecast. Not investment advice.</p>
<script>
const D=__DATA__;
const cols=[["symbol","Symbol"],["tf","TF"],["side","Side"],["pattern","Pattern"],["grade","Grade"],["score","Score /6"],["entry","Price"],["stop","Stoploss"],["target","Target"],["rrr","RRR"],["sr","S&R"],["vol","Volume"],["dow","Dow"],["ind","Indicators"],["zone","Zone"],["formation","Formation"],["signal_date","Signal date"]];
const TFN={D:"Daily",W:"Weekly",M:"Monthly",Q:"Quarterly"};
let sk="grade",sd=1;const $=i=>document.getElementById(i);
$("meta").textContent="Data as of "+D.price_date+" · scanned "+D.universe+" stocks · generated "+D.generated;
$("stats").innerHTML=D.stats.map(s=>`<div class="stat"><b>${TFN[s.tf]} ${s.side} · ${s.grade}</b><br>${s.trades} trades · ${s.win_rate}% win · ${s.avg_r} R/trade</div>`).join("");
[...new Set(D.rows.map(r=>r.pattern))].sort().forEach(p=>$("pt").add(new Option(p,p)));
const hd=$("hd");cols.forEach(([k,n])=>{const th=document.createElement("th");th.textContent=n;th.onclick=()=>{sd=sk==k?-sd:1;sk=k;draw()};hd.appendChild(th)});
function draw(){const q=$("q").value.trim().toUpperCase(),tf=$("tf").value,s=$("sd").value,g=$("gr").value,p=$("pt").value,z=$("zn").checked;
let r=D.rows.filter(x=>(!q||x.symbol.includes(q))&&(!tf||x.tf==tf)&&(!s||x.side==s)&&(!g||g.includes(x.grade))&&(!p||x.pattern==p)&&(!z||x.zone));
r.sort((a,b)=>{let A=a[sk],B=b[sk];if(A==B)return b.score-a.score||(b.rrr||0)-(a.rrr||0);if(A==null)return 1;if(B==null)return -1;return(A>B?1:-1)*sd});
$("cnt").textContent=r.length+" rows";const tb=$("tb");tb.innerHTML="";
r.forEach(x=>{const tr=document.createElement("tr");
cols.forEach(([k])=>{const td=document.createElement("td");let v=x[k];
if(k=="symbol"){const a=document.createElement("a");a.href=x.link;a.target="_blank";a.rel="noopener";a.textContent=v;td.appendChild(a)}
else{if(k=="tf")v=TFN[v];if(typeof v=="boolean")v=v?"✓":"✗";td.textContent=v==null?"-":v;if(k=="side")td.className=v}
tr.appendChild(td)});tb.appendChild(tr)})}
["q","tf","sd","gr","pt","zn"].forEach(i=>$(i).oninput=draw);draw();
</script></body></html>"""


def write_reports(rows, stats, universe, price_date, now):
    os.makedirs(S.RESULTS, exist_ok=True)
    os.makedirs(S.DOCS, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["grade"], "DWMQ".index(r["tf"]), -r["score"], -(r["rrr"] or 0)))
    pd.DataFrame(rows).to_csv(os.path.join(S.RESULTS, "ta_latest.csv"), index=False)
    payload = dict(rows=rows, stats=stats, universe=universe, price_date=price_date,
                   generated=now.strftime("%Y-%m-%d %H:%M IST"))
    with open(os.path.join(S.DOCS, "ta.html"), "w", encoding="utf-8") as f:
        f.write(HTML.replace("__DATA__", json.dumps(payload).replace("</", "<\\/")))
    return rows


def alert_new(rows, now):
    """Telegram only A and B signals that were not in the previous run."""
    path = os.path.join(S.RESULTS, "ta_state.json")
    good = [r for r in rows if r["grade"] in ("A", "B")]
    keys = [f"{r['symbol']}|{r['tf']}|{r['pattern']}|{r['signal_date']}" for r in good]
    try:
        with open(path) as f:
            prev = set(json.load(f)["keys"])
    except (OSError, ValueError, KeyError):
        prev = set()
    with open(path, "w") as f:
        json.dump(dict(date=str(now.date()), keys=keys), f)
    fresh = [r for r, k in zip(good, keys) if k not in prev]
    if not fresh:
        return
    lines = [f"TA checklist {now.strftime('%d %b %Y')} ({len(fresh)} new)"]
    for tf in TF:
        part = [r for r in fresh if r["tf"] == tf]
        if part:
            lines.append(f"\n{S.TF_NAMES[tf]}")
            lines += [f"{r['grade']} {r['side'].upper()} {r['symbol']}  {r['pattern']}  price {r['entry']}  "
                      f"SL {r['stop']}  T {r['target']}  RRR {r['rrr']}" for r in part[:40]]
            if len(part) > 40:
                lines.append(f"... and {len(part) - 40} more on the page")
    S.telegram("\n".join(lines))


# =============================== MAIN ===============================
def run_scan():
    now = dt.datetime.now(S.IST)
    symbols = S.load_symbols()
    results, failed = {}, 0
    t0 = time.time()

    def process(batch, chunk_size, pause):
        for i in range(0, len(batch), chunk_size):
            chunk = batch[i:i + chunk_size]
            got = S.download_chunk(chunk)
            for s in chunk:
                if s not in got:
                    continue
                try:
                    r = analyze(s, got[s], now)
                    if r and (s not in results or r["last_date"] >= results[s]["last_date"]):
                        results[s] = r
                except Exception as e:                   # noqa: BLE001
                    print(f"  {s}: analysis error {e}")
            print(f"{min(i + chunk_size, len(batch))}/{len(batch)} done, {len(results)} ok, {time.time() - t0:.0f}s")
            time.sleep(pause)

    process(symbols, S.CHUNK, 1.0)
    if not results:
        sys.exit("No data downloaded - nothing to report.")
    newest = max(r["last_date"] for r in results.values())
    stale = [s for s, r in results.items() if r["last_date"] < newest]
    if stale:
        print(f"Re-fetching {len(stale)} symbols with an old last candle")
        process(stale, 20, 2.0)
        newest = max(r["last_date"] for r in results.values())
    failed = len(symbols) - len(results)
    if failed > 0.25 * len(symbols):
        print(f"WARNING: {failed} of {len(symbols)} symbols have no result. Yahoo may be rate-limiting.")
    keep = [r for r in results.values()
            if (newest - r["last_date"]).days <= S.STALE_DAYS and r["price"] >= S.MIN_PRICE]
    keep = sorted(keep, key=lambda r: r["liq"], reverse=True)[:S.UNIVERSE_SIZE]
    stats = summarize(keep)
    rows = write_reports([x for r in keep for x in r["rows"]], stats, len(keep), str(newest.date()), now)
    alert_new(rows, now)
    print(f"\nUniverse {len(keep)} stocks, data to {newest.date()}, {len(rows)} signals")
    if rows:
        print(pd.DataFrame(rows).groupby(["tf", "grade"]).size().to_string())
    print(pd.DataFrame(stats).to_string(index=False))


def dump(sym, tf):
    now = dt.datetime.now(S.IST)
    got = S.download_chunk([sym])
    if sym not in got:
        sys.exit(f"No data for {sym}")
    bars, _, _ = S.to_timeframe(S.clean(got[sym]), tf, now)
    a = prepare(*(bars[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "Volume")), tf)
    signals = sorted(candle_patterns(a) + dow_signals(a), key=lambda s: s[0])
    print(f"{sym} {S.TF_NAMES[tf]} - last 15 signals (entry = signal candle close)")
    for sig in signals[-15:]:
        r = checklist(a, sig, float(a["c"][sig[0]]))
        if r is None:
            continue
        target = "-" if r["target"] is None else f"{r['target']:.2f}"
        rrr = "-" if r["rrr"] is None else f"{r['rrr']:.2f}"
        print(f"{bars.index[sig[0]].date()}  {'Buy ' if sig[1] > 0 else 'Sell'}  {sig[2]:18} grade {r['grade']}  "
              f"close {a['c'][sig[0]]:.2f} SL {r['stop']:.2f} T {target} RRR {rrr}  "
              f"S&R={r['sr']} vol={r['vol']} dow={r['dow']} ind={r['ind']} {r['formation']}")
    print("Support / resistance now:", [round(x, 2) for x in sr_levels(a, a["n"] - 1, a["n"])])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", metavar="SYMBOL")
    ap.add_argument("--tf", default="D", choices=list(TF))
    args = ap.parse_args()
    if args.dump:
        dump(args.dump.strip().upper(), args.tf)
    else:
        run_scan()
