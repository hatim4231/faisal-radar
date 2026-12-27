"""تدقيق الأسعار: Alpaca (اللي نستخدمه) مقابل ياهو، لكل أسهم المجال، آخر 5 جلسات مكتملة. (تشخيص فقط)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import yfinance as yf
import scanner as data
import alpaca_data as A

cfg = data.load_cfg()
uni = [t for t in data.get_universe(cfg) if "-" not in t]
print("المجال:", len(uni))
al = A.daily(uni, days=30)
yh = yf.download(uni, period="1mo", interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
rows = []
for t in uni:
    a = al.get(t)
    try:
        y = yh[t].dropna(how="all")
    except Exception:
        continue
    if a is None or y is None or len(y) < 3 or len(a) < 3:
        continue
    a = a.copy(); a.index = pd.to_datetime(a.index).tz_localize(None).normalize()
    y = y.copy(); y.index = pd.to_datetime(y.index).tz_localize(None).normalize()
    for dt in a.index[-5:]:
        if dt not in y.index:
            rows.append({"t": t, "d": dt.date(), "miss": True}); continue
        ra, ry = a.loc[dt], y.loc[dt]
        rows.append({"t": t, "d": dt.date(), "miss": False, "ac": ra.Close, "yc": ry.Close, "ah": ra.High, "yh": ry.High,
                     "al": ra.Low, "yl": ry.Low, "av": ra.Volume, "yv": ry.Volume})
df = pd.DataFrame(rows)
print("مقارنات:", len(df), "· يوم ناقص بياهو:", int(df.miss.sum()))
d = df[~df.miss].copy()
for k in ("c", "h", "l"):
    d[f"e{k}"] = (d[f"a{k}"] / d[f"y{k}"] - 1).abs() * 100
d["ev"] = (d.av / d.yv.replace(0, np.nan) - 1).abs() * 100
for k, nm in (("c", "الإغلاق"), ("h", "أعلى سعر"), ("l", "أدنى سعر"), ("v", "الفوليوم")):
    e = d[f"e{k}"].dropna()
    print(f"{nm}: وسيط الفرق {e.median():.2f}% · ≤0.5% {(e<=0.5).mean()*100:.1f}% · ≤1% {(e<=1).mean()*100:.1f}% · >3% {(e>3).mean()*100:.1f}% · >10% {(e>10).mean()*100:.1f}%")
print("\nأسوأ 25 فرق بالإغلاق:")
for _, r in d.sort_values("ec", ascending=False).head(25).iterrows():
    print(f"  {r.t:<6} {r.d}  Alpaca {r.ac:.4f}  ياهو {r.yc:.4f}  فرق {r.ec:.1f}%  · أعلى {r.ah:.3f}/{r.yh:.3f} · فوليوم {r.av:,.0f}/{r.yv:,.0f}")
by = d.groupby("d").ec.apply(lambda s: f"وسيط {s.median():.2f}% · >1% {(s>1).mean()*100:.1f}%")
print("\nحسب اليوم:"); print(by.to_string())
bad = d[d.ec > 3].t.unique()
print(f"\nأسهم فيها فرق إغلاق >3% بأي يوم: {len(bad)} من {d.t.nunique()}")
