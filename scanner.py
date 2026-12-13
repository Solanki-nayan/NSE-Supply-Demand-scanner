#!/usr/bin/env python3
"""
NSE Supply/Demand zone scanner.

A Python port of the "Verified Supply Demand Zones" Pine indicator, run over the
most liquid NSE stocks on Daily / Weekly / Monthly / Quarterly candles.

  python scanner.py                                  full scan -> results/ and docs/
  python scanner.py --dump BAJAJCON --tf W           print every zone for one stock
                                                     (compare with your TradingView chart)
"""
import argparse
import datetime as dt
import html
import io
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.signal import lfilter

# ============================== CONFIG ==============================
# Same defaults as the Pine indicator.
PARAMS = dict(
    maxBase=6, basePct=0.6, legAtr=1.1, legBody=0.5, bosLen=5,
    useVol=False, volMult=1.2, maxWidth=3.0, minScore=40,
    rr=2.0, maxZones=80, useTrend=True,
)

# Per timeframe: Yahoo resample rule, trend EMA length, warm-up bars,
# max bars to use, and how close (in %) price must be to count as "NEAR".
# Quarterly uses a shorter EMA/warm-up (a 50-quarter EMA needs 12+ years).
TF = {
    "D": dict(freq=None,     ema=50, warm=50, bars=5000, near=2.0),
    "W": dict(freq="W-FRI",  ema=50, warm=50, bars=5000, near=4.0),
    "M": dict(freq="M",      ema=50, warm=50, bars=5000, near=7.0),
    "Q": dict(freq="Q",      ema=20, warm=20, bars=5000, near=10.0),
}
TF_NAMES = {"D": "Daily", "W": "Weekly", "M": "Monthly", "Q": "Quarterly"}

UNIVERSE_SIZE = int(os.getenv("UNIVERSE_SIZE", "2000"))   # top N by traded value
MIN_PRICE = float(os.getenv("MIN_PRICE", "10"))           # ignore stocks below this
LIQ_DAYS = 50                                             # days used to rank liquidity
HISTORY = os.getenv("HISTORY", "20y")                     # Yahoo history to download
CHUNK = int(os.getenv("CHUNK", "50"))                     # tickers per Yahoo request
MARKET_CLOSE = dt.time(16, 0)                             # candle counts as closed after this (IST)
STALE_DAYS = 3                                            # drop stocks whose last bar is older than this vs newest
ADJUST = os.getenv("ADJUST", "1") == "1"                  # 1 = dividend-adjusted prices (Yahoo default), 0 = split-adjusted only

NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]
IST = ZoneInfo("Asia/Kolkata")
INF = 10 ** 9
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
DOCS = os.path.join(HERE, "docs")


# ============================ ZONE ENGINE ===========================
class Zone:
    __slots__ = ("demand", "t", "n", "top", "bot", "score",
                 "broken_at", "evicted_at", "touch", "result")

    def __init__(self, demand, t, n, top, bot, score, broken_at):
        self.demand, self.t, self.n = demand, t, n
        self.top, self.bot, self.score = top, bot, score
        self.broken_at, self.evicted_at = broken_at, INF
        self.touch, self.result = None, None       # filled by evaluate()


def rma(x, length):
    """TradingView ta.rma: SMA seed, then Wilder smoothing."""
    out = np.full(len(x), np.nan)
    if len(x) < length:
        return out
    a = 1.0 / length
    seed = float(np.mean(x[:length]))
    out[length - 1] = seed
    if len(x) > length:
        y, _ = lfilter([a], [1.0, -(1.0 - a)], x[length:], zi=[(1.0 - a) * seed])
        out[length:] = y
    return out


def shift(x, k):
    """x[k] in Pine terms (value k bars ago), NaN-filled."""
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def first_idx(mask):
    """Index of first True in a boolean array, or -1."""
    if mask.size == 0:
        return -1
    i = int(mask.argmax())
    return i if mask[i] else -1


def detect_zones(o, h, l, c, v, ema_len, warm, P=PARAMS):
    """Return every zone the indicator would ever create on these (closed) bars."""
    n = len(c)
    if n < max(warm, 20) + 3:
        return []
    rng = h - l
    body = np.abs(c - o)
    pc = shift(c, 1)
    tr = np.maximum.reduce([rng, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = rng[0]
    atr = rma(tr, 14)
    atr1 = shift(atr, 1)
    with np.errstate(invalid="ignore"):
        is_base = (rng <= 0) | ((body <= P["basePct"] * rng) & (rng <= 1.2 * atr))
    b = is_base.astype(np.int64)
    cs = np.cumsum(b)
    run = cs - np.maximum.accumulate(np.where(~is_base, cs, 0))
    nb = np.minimum(shift(run.astype(float), 1), P["maxBase"])
    nb = np.nan_to_num(nb, nan=0.0).astype(np.int64)

    vavg1 = shift(pd.Series(v).rolling(20).mean().to_numpy(), 1)
    with np.errstate(invalid="ignore"):
        has_vol = P["useVol"] & (vavg1 > 0)
        vol_ok = (~has_vol) | (v >= P["volMult"] * vavg1)
        strong = (rng >= P["legAtr"] * atr1) & (body >= P["legBody"] * rng) & vol_ok

    hh1 = shift(pd.Series(h).rolling(P["bosLen"]).max().to_numpy(), 1)
    ll1 = shift(pd.Series(l).rolling(P["bosLen"]).min().to_numpy(), 1)
    ema = pd.Series(c).ewm(span=ema_len, adjust=False).mean().to_numpy()
    ema5 = shift(ema, 5)

    idx = np.arange(n)
    cand = np.flatnonzero((nb > 0) & strong & (idx > warm))

    zones, active = [], []
    for t in cand:
        k = int(nb[t])
        sl = slice(t - k, t)
        bh, bl = h[sl].max(), l[sl].min()
        body_hi = np.maximum(o[sl], c[sl]).max()
        body_lo = np.minimum(o[sl], c[sl]).min()
        up = c[t] > o[t] and c[t] > bh and c[t] > hh1[t]
        dn = c[t] < o[t] and c[t] < bl and c[t] < ll1[t]
        if P["useTrend"]:
            up = up and c[t] > ema[t] and ema[t] > ema5[t]
            dn = dn and c[t] < ema[t] and ema[t] < ema5[t]
        if not (up or dn):
            continue
        top = body_hi if up else max(bh, h[t])
        bot = min(bl, l[t]) if up else body_lo
        hgt = top - bot

        s1 = min(35.0, 35.0 * (rng[t] / atr1[t]) / 2.5)
        s2 = 25.0 if k <= 2 else (18.0 if k <= 4 else 10.0)
        hv = P["useVol"] and vavg1[t] > 0
        s3 = min(20.0, 10.0 * v[t] / vavg1[t]) if hv else 10.0
        s4 = 20.0 * body[t] / rng[t]
        score = int(np.floor(s1 + s2 + s3 + s4 + 0.5))

        active = [z for z in active if z.broken_at > t]      # zones closed through by bar t are gone
        if hgt <= 0 or hgt > P["maxWidth"] * atr1[t] or score < P["minScore"]:
            continue
        if any(z.demand == up and top >= z.bot and bot <= z.top for z in active):
            continue

        tail = c[t + 1:]
        j = first_idx(tail < bot) if up else first_idx(tail > top)
        z = Zone(bool(up), int(t), k, float(top), float(bot), score, t + 1 + j if j >= 0 else INF)
        zones.append(z)
        active.append(z)
        if len(active) > P["maxZones"]:
            active.pop(0).evicted_at = int(t)
    return zones


def evaluate(zones, h, l, last, P=PARAMS):
    """Fill touch / win-loss result for each zone using bars up to `last` (inclusive)."""
    rr = P["rr"]
    for z in zones:
        cut = min(last, z.evicted_at, z.broken_at)
        t = z.t
        if cut <= t:
            continue
        m = (l[t + 1:cut + 1] <= z.top) if z.demand else (h[t + 1:cut + 1] >= z.bot)
        j = first_idx(m)
        if j < 0:
            continue
        je = t + 1 + j
        z.touch = je
        g = z.top - z.bot
        if z.demand:
            stop = l[je:cut + 1] < z.bot
            tgt = h[je + 1:cut + 1] >= z.top + rr * g
        else:
            stop = h[je:cut + 1] > z.top
            tgt = l[je + 1:cut + 1] <= z.bot - rr * g
        s = first_idx(stop)
        s = je + s if s >= 0 else INF
        g_ = first_idx(tgt)
        g_ = je + 1 + g_ if g_ >= 0 else INF
        if s == INF and g_ == INF:
            z.result = "open"
        elif s <= g_:
            z.result = "loss"
        else:
            z.result = "win"


# ============================ DATA HANDLING =========================
def to_timeframe(df, tf, now):
    """Resample daily OHLCV to a timeframe. Returns (closed_bars, partial_high, partial_low)."""
    cfg = TF[tf]
    if cfg["freq"] is None:
        g = df.copy()
        g["pend"] = g.index.normalize()
    else:
        per = df.index.to_period(cfg["freq"])
        grp = df.groupby(per)
        g = grp.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
                    Close=("Close", "last"), Volume=("Volume", "sum"))
        g["pend"] = g.index.end_time.normalize()
        g.index = df.index.to_series().groupby(per).last().to_numpy()
    last_end = g["pend"].iloc[-1].date()
    today, now_t = now.date(), now.time()
    closed = today > last_end or (today == last_end and now_t >= MARKET_CLOSE)
    ph = pl = None
    if not closed:
        ph, pl = float(g["High"].iloc[-1]), float(g["Low"].iloc[-1])
        g = g.iloc[:-1]
    return g.iloc[-cfg["bars"]:], ph, pl


def clean(df):
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.DatetimeIndex(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)
    return df


def tv_link(sym):
    return f"https://in.tradingview.com/chart/?symbol=NSE%3A{sym.replace('&', '%26')}"


def analyze(sym, raw, now):
    """All timeframes for one symbol -> dict with rows, stats, liquidity."""
    df = clean(raw)
    if len(df) < 60:
        return None
    px = float(df["Close"].iloc[-1])
    liq = float((df["Close"] * df["Volume"]).tail(LIQ_DAYS).median())
    out = dict(sym=sym, last_date=df.index[-1], price=px, liq=liq, rows=[], stats={}, zones={})
    for tf in TF:
        bars, ph, pl = to_timeframe(df, tf, now)
        a = {k: bars[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "Volume")}
        o, h, l, c, v = a["Open"], a["High"], a["Low"], a["Close"], a["Volume"]
        cfg = TF[tf]
        zs = detect_zones(o, h, l, c, v, cfg["ema"], cfg["warm"])
        last = len(c) - 1
        evaluate(zs, h, l, last)
        out["zones"][tf] = (bars.index, zs, last)
        for z in zs:                                    # scoreboard (resolved trades only)
            if z.result in ("win", "loss"):
                key = f"{tf}|{'demand' if z.demand else 'supply'}"
                w = out["stats"].setdefault(key, [0, 0])
                w[0 if z.result == "win" else 1] += 1
        for z in zs:
            if z.broken_at <= last or z.evicted_at != INF:
                continue
            res = classify(z, px, cfg["near"])
            is_new = z.t == last
            if res is None or (res[0] == "FAR" and not is_new):
                continue
            tested = z.touch is not None
            if not tested and ph is not None:           # touched by the still-open candle?
                tested = (pl <= z.top) if z.demand else (ph >= z.bot)
            out["rows"].append(dict(
                symbol=sym, tf=tf, type="Demand" if z.demand else "Supply",
                status=res[0], new=bool(is_new), low=round(z.bot, 2), high=round(z.top, 2),
                dist=round(res[1], 2), price=round(px, 2), score=z.score,
                tested=bool(tested), zone_date=str(bars.index[z.t].date()),
                price_date=str(df.index[-1].date()), link=tv_link(sym)))
    return out


def classify(z, px, near_pct):
    """(status, distance%) or None if price has already gone through the zone."""
    if z.demand:
        if px < z.bot:
            return None
        if px <= z.top:
            return "AT ZONE", 0.0
        d = (px - z.top) / px * 100
    else:
        if px > z.top:
            return None
        if px >= z.bot:
            return "AT ZONE", 0.0
        d = (z.bot - px) / px * 100
    return ("NEAR" if d <= near_pct else "FAR"), d


# ============================ UNIVERSE / DOWNLOAD ===================
def load_symbols():
    import requests
    ua = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
          "Accept": "text/csv,*/*"}
    cache = os.path.join(HERE, "universe_cache.csv")
    for url in NSE_URLS:
        try:
            r = requests.get(url, headers=ua, timeout=40)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = [c.strip() for c in df.columns]
            df = df[df["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
            syms = sorted(set(df["SYMBOL"].astype(str).str.strip()))
            if len(syms) > 1000:
                pd.DataFrame({"SYMBOL": syms}).to_csv(cache, index=False)
                print(f"Universe: {len(syms)} NSE symbols from {url}")
                return syms
        except Exception as e:                       # noqa: BLE001
            print(f"  could not read {url}: {e}")
    for name in (os.path.join(HERE, "universe.csv"), cache):
        if os.path.exists(name):
            syms = sorted(set(pd.read_csv(name)["SYMBOL"].astype(str).str.strip()))
            print(f"Universe: {len(syms)} symbols from {os.path.basename(name)} (NSE list not reachable)")
            return syms
    sys.exit("Could not get the NSE symbol list. Put a universe.csv (column SYMBOL) next to scanner.py.")


def download_chunk(symbols, adjust=None):
    import yfinance as yf
    tickers = [s + ".NS" for s in symbols]
    for attempt in range(3):
        try:
            data = yf.download(tickers, period=HISTORY, interval="1d",
                               auto_adjust=ADJUST if adjust is None else adjust, group_by="ticker", progress=False, threads=True, timeout=60)
            if data is not None and len(data):
                break
        except Exception as e:                       # noqa: BLE001
            print(f"  download error ({e}); retry {attempt + 1}")
        time.sleep(5 * (attempt + 1))
    else:
        return {}
    out = {}
    for s, t in zip(symbols, tickers):
        try:
            d = data[t] if isinstance(data.columns, pd.MultiIndex) else data
            d = d.dropna(subset=["Close"])
            if len(d):
                out[s] = d
        except KeyError:
            pass
    return out


# ============================ REPORTING =============================
def summarize_stats(results):
    agg = {}
    for r in results:
        for key, (w, lo) in r["stats"].items():
            a = agg.setdefault(key, [0, 0])
            a[0] += w
            a[1] += lo
    rr = PARAMS["rr"]
    out = []
    for key in sorted(agg):
        tf, typ = key.split("|")
        w, lo = agg[key]
        n = w + lo
        out.append(dict(tf=tf, type=typ.capitalize(), trades=n, wins=w,
                        win_rate=round(100 * w / n, 1) if n else None,
                        avg_r=round((w * rr - lo) / n, 2) if n else None))
    return out


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Supply Demand Scanner</title><style>
:root{--bg:#fff;--fg:#1c2330;--mut:#6b7585;--line:#e3e7ee;--card:#f6f8fb;--g:#0a8a4a;--r:#c8352e;--acc:#2456d6}
@media(prefers-color-scheme:dark){:root{--bg:#0f1319;--fg:#e6eaf0;--mut:#8b96a8;--line:#252d3a;--card:#171d27;--g:#3ccf84;--r:#ff6b63;--acc:#7ea2ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;padding:16px}
h1{font-size:20px;margin:0 0 4px}.mut{color:var(--mut)}.bar{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
select,input[type=search]{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:7px 10px;font:inherit}
.chk{display:flex;align-items:center;gap:6px}.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;min-width:860px}th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{position:sticky;top:0;background:var(--card);cursor:pointer;user-select:none;font-weight:600}
a{color:var(--acc);text-decoration:none}.D{color:var(--g);font-weight:600}.S{color:var(--r);font-weight:600}
.pill{padding:2px 8px;border-radius:99px;background:var(--card);border:1px solid var(--line);font-size:12px}
.at{background:var(--acc);color:#fff;border-color:var(--acc)}.new{border-color:var(--g);color:var(--g)}
.stats{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px}
</style></head><body>
<h1>Supply / Demand scanner</h1><div class="mut" id="meta"></div>
<div class="stats" id="stats"></div>
<div class="bar"><input type="search" id="q" placeholder="Search symbol">
<select id="tf"><option value="">All timeframes</option><option value="D">Daily</option><option value="W">Weekly</option><option value="M">Monthly</option><option value="Q">Quarterly</option></select>
<select id="ty"><option value="">Demand + Supply</option><option>Demand</option><option>Supply</option></select>
<select id="st"><option value="">All statuses</option><option>AT ZONE</option><option>NEAR</option><option>FAR</option></select>
<label class="chk"><input type="checkbox" id="nw"> New zones only</label>
<label class="chk"><input type="checkbox" id="fr"> Fresh zones only</label><span class="mut" id="cnt"></span></div>
<div class="wrap"><table><thead><tr id="hd"></tr></thead><tbody id="tb"></tbody></table></div>
<p class="mut">Win rate = first retest of each zone reaches the target (R multiple) before the stop, measured on the same stocks and timeframe. It is a historical check, not a forecast. Not investment advice.</p>
<script>
const D=__DATA__;
const cols=[["symbol","Symbol"],["tf","TF"],["type","Type"],["status","Status"],["low","Zone low"],["high","Zone high"],["dist","Away %"],["price","Price"],["price_date","Price date"],["score","Score"],["tested","Fresh?"],["zone_date","Zone date"]];
const TFN={D:"Daily",W:"Weekly",M:"Monthly",Q:"Quarterly"};
let sk="status",sd=1;const $=i=>document.getElementById(i);
$("meta").textContent="Data as of "+D.price_date+" · scanned "+D.universe+" stocks · generated "+D.generated;
$("stats").innerHTML=D.stats.map(s=>`<div class="stat"><b>${TFN[s.tf]} ${s.type}</b><br>${s.trades} tests · ${s.win_rate??"-"}% win · ${s.avg_r??"-"} R/trade</div>`).join("");
const hd=$("hd");cols.forEach(([k,n])=>{const th=document.createElement("th");th.textContent=n;th.onclick=()=>{sd=sk==k?-sd:1;sk=k;draw()};hd.appendChild(th)});
const rank={"AT ZONE":0,"NEAR":1,"FAR":2};
function draw(){const q=$("q").value.trim().toUpperCase(),tf=$("tf").value,ty=$("ty").value,st=$("st").value,nw=$("nw").checked,fr=$("fr").checked;
let r=D.rows.filter(x=>(!q||x.symbol.includes(q))&&(!tf||x.tf==tf)&&(!ty||x.type==ty)&&(!st||x.status==st)&&(!nw||x.new)&&(!fr||!x.tested));
r.sort((a,b)=>{let A=a[sk],B=b[sk];if(sk=="status"){A=rank[A];B=rank[B];if(A==B){A=a.dist;B=b.dist}}return(A>B?1:A<B?-1:0)*sd});
$("cnt").textContent=r.length+" rows";const tb=$("tb");tb.innerHTML="";
r.forEach(x=>{const tr=document.createElement("tr");
const a=document.createElement("a");a.href=x.link;a.target="_blank";a.rel="noopener";a.textContent=x.symbol;
const cells=[a,TFN[x.tf],x.type,null,x.low,x.high,x.dist,x.price,x.price_date,x.score,x.tested?"Tested":"Fresh",x.zone_date];
cells.forEach((v,i)=>{const td=document.createElement("td");
if(i==3){const p=document.createElement("span");p.className="pill"+(x.status=="AT ZONE"?" at":"");p.textContent=x.status;td.appendChild(p);
if(x.new){const n=document.createElement("span");n.className="pill new";n.style.marginLeft="6px";n.textContent="NEW";td.appendChild(n)}}
else if(v instanceof Node)td.appendChild(v);else{td.textContent=v;if(i==2)td.className=x.type=="Demand"?"D":"S"}
tr.appendChild(td)});tb.appendChild(tr)})}
["q","tf","ty","st","nw","fr"].forEach(i=>$(i).oninput=draw);draw();
</script></body></html>"""


def write_reports(rows, stats, universe, price_date, now):
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(DOCS, exist_ok=True)
    rank = {"AT ZONE": 0, "NEAR": 1, "FAR": 2}
    rows = sorted(rows, key=lambda r: ("DWMQ".index(r["tf"]), rank[r["status"]], r["dist"]))
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "latest.csv"), index=False)
    payload = dict(rows=rows, stats=stats, universe=universe, price_date=price_date,
                   generated=now.strftime("%Y-%m-%d %H:%M IST"))
    with open(os.path.join(RESULTS, "stats.json"), "w") as f:
        json.dump(dict(stats=stats, universe=universe, price_date=price_date), f, indent=1)
    data = json.dumps(payload).replace("</", "<\\/")
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(HTML.replace("__DATA__", data))
    return rows


def row_key(r):
    return f"{r['symbol']}|{r['tf']}|{r['type']}|{r['low']}|{r['high']}|{r['status']}|{int(r['new'])}"


def telegram(text):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    import requests
    for i in range(0, len(text), 3800):
        try:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[i:i + 3800],
                                "disable_web_page_preview": "true"}, timeout=30)
        except Exception as e:                       # noqa: BLE001
            print("telegram failed:", e)


def alert_new(rows, now):
    """Telegram only the rows that were not in the previous run."""
    path = os.path.join(RESULTS, "state.json")
    prev = None
    if os.path.exists(path):
        try:
            prev = set(json.load(open(path))["keys"])
        except Exception:                            # noqa: BLE001
            prev = None
    keys = [row_key(r) for r in rows]
    json.dump(dict(date=str(now.date()), keys=keys), open(path, "w"))
    if prev is None:
        telegram(f"Supply/Demand scanner is live. First run found {len(rows)} rows. "
                 "From the next run you will only get what is new.")
        return
    fresh = [r for r, k in zip(rows, keys) if k not in prev and (r["status"] != "FAR" or r["new"])]
    if not fresh:
        return
    lines = [f"Supply/Demand alerts {now.strftime('%d %b %Y')} ({len(fresh)} new)"]
    for tf in TF:
        part = [r for r in fresh if r["tf"] == tf]
        if not part:
            continue
        lines.append(f"\n{TF_NAMES[tf]}")
        for r in part[:60]:
            tag = "NEW ZONE" if r["new"] else r["status"]
            lines.append(f"{r['type'][0]} {r['symbol']}  {tag}  zone {r['low']}-{r['high']}  "
                         f"price {r['price']} ({r['dist']}% away)  score {r['score']}")
        if len(part) > 60:
            lines.append(f"... and {len(part) - 60} more on the page")
    telegram("\n".join(lines))


# ============================ MAIN ==================================
def run_scan():
    now = dt.datetime.now(IST)
    symbols = load_symbols()
    results, failed = [], []
    t0 = time.time()
    for i in range(0, len(symbols), CHUNK):
        chunk = symbols[i:i + CHUNK]
        got = download_chunk(chunk)
        for s in chunk:
            if s not in got:
                failed.append(s)
                continue
            try:
                r = analyze(s, got[s], now)
                if r:
                    results.append(r)
            except Exception as e:                   # noqa: BLE001
                print(f"  {s}: analysis error {e}")
                failed.append(s)
        print(f"{min(i + CHUNK, len(symbols))}/{len(symbols)} done, {len(results)} ok, "
              f"{len(failed)} failed, {time.time() - t0:.0f}s")
        time.sleep(1.0)
    newest = max((r["last_date"] for r in results), default=None)
    stale = [r["sym"] for r in results if r["last_date"] < newest]
    if stale:                                         # Yahoo sometimes lags a day on some tickers
        print(f"Re-fetching {len(stale)} symbols whose last bar is older than {newest.date()}")
        fixed = {}
        for i in range(0, len(stale), 20):
            fixed.update(download_chunk(stale[i:i + 20]))
            time.sleep(2.0)
        for s_, raw in fixed.items():
            try:
                r = analyze(s_, raw, now)
            except Exception:                         # noqa: BLE001
                continue
            if r and r["last_date"] > next(x["last_date"] for x in results if x["sym"] == s_):
                results = [x for x in results if x["sym"] != s_] + [r]
    if len(failed) > 0.25 * len(symbols) or not results:
        print(f"WARNING: {len(failed)} of {len(symbols)} symbols failed to download "
              "(Yahoo may be rate-limiting). Results may be incomplete.")
    if not results:
        sys.exit("No data downloaded - nothing to report.")
    newest = max(r["last_date"] for r in results)
    keep = [r for r in results if (newest - r["last_date"]).days <= STALE_DAYS and r["price"] >= MIN_PRICE]
    keep.sort(key=lambda r: r["liq"], reverse=True)
    keep = keep[:UNIVERSE_SIZE]
    rows = [row for r in keep for row in r["rows"]]
    stats = summarize_stats(keep)
    rows = write_reports(rows, stats, len(keep), str(newest.date()), now)
    alert_new(rows, now)
    by = pd.DataFrame(rows)
    print(f"\nUniverse {len(keep)} stocks, data to {newest.date()}, {len(rows)} rows")
    if len(by):
        print(by.groupby(["tf", "status"]).size().to_string())
    print(pd.DataFrame(stats).to_string(index=False))


def dump(sym, tf):
    """Print candles and every zone for one stock, with and without dividend adjustment,
    so it can be compared with the TradingView chart."""
    import yfinance as yf
    now = dt.datetime.now(IST)
    for adjust in (True, False):
        raw = yf.download(sym + ".NS", period=HISTORY, interval="1d", auto_adjust=adjust, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = clean(raw)
        bars, ph, pl = to_timeframe(df, tf, now)
        a = {k: bars[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "Volume")}
        cfg = TF[tf]
        zs = detect_zones(a["Open"], a["High"], a["Low"], a["Close"], a["Volume"], cfg["ema"], cfg["warm"])
        last = len(bars) - 1
        evaluate(zs, a["High"], a["Low"], last)
        print("=" * 78)
        print(f"{sym} {TF_NAMES[tf]} | {'DIVIDEND-ADJUSTED' if adjust else 'UNADJUSTED (split-adjusted only)'}")
        print(f"last daily bar {df.index[-1].date()} close {df['Close'].iloc[-1]:.2f}; {len(bars)} closed {tf} bars"
              + (f"; open candle so far H {ph:.2f} L {pl:.2f}" if ph is not None else ""))
        print("Last 8 closed candles:")
        print(bars[["Open", "High", "Low", "Close"]].tail(8).round(2).to_string())
        print(f"{'Type':7}{'Zone date':12}{'Low':>10}{'High':>10}{'Score':>6}  Status")
        for z in zs:
            status = ("Broken " + str(bars.index[z.broken_at].date())) if z.broken_at <= last else \
                     ("Evicted" if z.evicted_at != INF else ("Tested" if z.touch is not None else "Fresh"))
            print(f"{'Demand' if z.demand else 'Supply':7}{str(bars.index[z.t].date()):12}"
                  f"{z.bot:10.2f}{z.top:10.2f}{z.score:6d}  {status}  {z.result or ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", metavar="SYMBOL")
    ap.add_argument("--tf", default="W", choices=list(TF))
    args = ap.parse_args()
    if args.dump:
        dump(args.dump.strip().upper(), args.tf)
    else:
        run_scan()
