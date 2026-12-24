"""Pradeep Bonde 2LYNCH scanner for NSE (Nifty 500). Writes public/results.json"""
import io, json, os, datetime as dt
import numpy as np, pandas as pd, requests, yfinance as yf

MIN_GAIN, MIN_VOL, MIN_PRICE, MIN_TURNOVER_CR = 0.04, 100_000, 20, 5
URLS = ["https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"]

def symbols():
    for u in URLS:
        try:
            r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text))["Symbol"].tolist()
        except Exception as e:
            print("list failed:", u, e)
    if os.path.exists("symbols.csv"):
        return pd.read_csv("symbols.csv")["Symbol"].tolist()
    raise SystemExit("Nifty 500 list nahi mili: symbols.csv (column: Symbol) repo me daalo")

def check(d):
    """d: daily OHLCV, last row = breakout day. None if no 4% breakout."""
    if len(d) < 90: return None
    o, h, l, c, v = (d[k].values for k in ["Open", "High", "Low", "Close", "Volume"])
    ret = np.r_[0, c[1:] / c[:-1] - 1]
    turnover = np.mean(c[-51:-1] * v[-51:-1]) / 1e7
    if not (ret[-1] >= MIN_GAIN and v[-1] > v[-2] and v[-1] >= MIN_VOL
            and c[-1] >= MIN_PRICE and turnover >= MIN_TURNOVER_CR):
        return None
    r1, r2 = ret[-2], ret[-3]
    rng = h - l
    two = not (r1 > 0 and r2 > 0 and r1 + r2 > 0.01)
    n = r1 < 0 or (r1 < 0.01 and rng[-2] <= np.mean(rng[-12:-2]))
    close_pos = (c[-1] - l[-1]) / rng[-1] if rng[-1] else 1
    # base = last 40 din ke high ke baad se kal tak
    p = len(c) - 41 + int(np.argmax(h[-41:-1]))
    leg = c[p-39:p+1]
    x = np.arange(len(leg))
    r2fit = np.corrcoef(x, np.log(leg))[0, 1] ** 2
    linear = leg[-1] / leg.min() - 1 >= 0.15 and r2fit >= 0.7 and leg[-1] > leg[0]
    base = slice(p + 1, len(c) - 1)
    days = len(c) - 2 - p
    orderly = bool(3 <= days <= 25 and l[base].min() / h[p] - 1 >= -0.15
                   and (ret[base] <= -0.04).sum() <= 1
                   and v[base].mean() < v[p-19:p+1].mean())
    # young: pichhle 60 din me kitne 4% breakouts (20-day closing high) aa chuke
    prior, last = 0, -99
    for i in range(len(c) - 61, len(c) - 1):
        if ret[i] >= 0.04 and v[i] > v[i-1] and c[i] > c[i-20:i].max() and i - last > 5:
            prior, last = prior + 1, i
    checks = {"2": two, "L": linear, "Y": prior <= 2, "N": n, "C": orderly, "H": close_pos >= 0.7}
    checks = {k: bool(val) for k, val in checks.items()}
    return {"close": round(float(c[-1]), 2), "gain": round(float(ret[-1]) * 100, 2),
            "vol_x": round(float(v[-1] / np.mean(v[-51:-1])), 2), "stop": round(float(l[-1]), 2),
            "risk": round(float((c[-1] - l[-1]) / c[-1]) * 100, 2), "base_days": days,
            "checks": checks, "score": sum(checks.values())}

def main():
    syms = symbols()
    data = yf.download([s + ".NS" for s in syms], period="1y", group_by="ticker",
                       auto_adjust=True, threads=True, progress=False)
    frames = {}
    for s in syms:
        try:
            d = data[s + ".NS"].dropna()
            if len(d): frames[s] = d
        except KeyError:
            pass
    if len(frames) < len(syms) * 0.6:
        raise SystemExit(f"Sirf {len(frames)}/{len(syms)} stocks ka data aaya, dobara run karo")
    last = max(d.index[-1] for d in frames.values())
    rows = []
    for s, d in frames.items():
        if d.index[-1] != last: continue
        res = check(d)
        if res:
            t = d.tail(180)
            bars = [[str(i.date()), *[round(float(x), 2) for x in r[:4]], int(r[4])]
                    for i, r in zip(t.index, t[["Open", "High", "Low", "Close", "Volume"]].values)]
            rows.append({"symbol": s, **res, "bars": bars})
    rows.sort(key=lambda r: (-r["score"], r["risk"]))
    os.makedirs("public", exist_ok=True)
    with open("public/results.json", "w") as f:
        json.dump({"date": str(last.date()), "scanned": len(frames), "rows": rows}, f)
    print(last.date(), len(rows), "breakouts")

if __name__ == "__main__":
    main()
