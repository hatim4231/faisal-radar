"""
اختبار «الرادار الماسي» (طلب أبوفرح 2026-12-19: «اختبره») — سهم الارتكاز من كتاب «طريقة فيصل»، نفس كاشف almasi_rules.detect(fast=True).
البيانات والمرجع نفس diag/abubadr_w.py: كل أسهم Alpaca مع المشطوبة ~3 سنين، يومي، 0.5-10$، فوليوم 20 ≥ 60K،
مرجع = كل الأيام المؤهلة بنفس السنة + فئة السعر + شريحة التذبذب (دخول بالإغلاق)، أول ظهور كل 20 جلسة، هامش 95% مجمّع بالسهم، نصين.
الحالات الفنية (بدون الشورت/SEC/HRT — ما لها تاريخ):
  D  💎 فني  = المسار كامل + ثبت جلستين+ + نازل 30%+ + أدنى RSI ≤ 30 + بدون شموع قروبات + ≤10% فوق الدعم + ما سبق له ارتفاع +50%
  N  🟡 فني  = عند منطقة القرار (ثبت / سحب ورجع / يختبر) + نازل + ما سبق له ارتفاع (الأوسع)
  D_prior    = نفس 💎 لكن سبق له ارتفاع +50% (اللي ينشال بقرار «كلام الكتاب») — للمقارنة
الدخول بإغلاق يوم الإشارة. القياسات: +20%/10ج · +50%/20ج · +100%/60ج (هدف فيصل «ربح يتجاوز 100%») · نزيف −30%/20ج · عائد 20ج ·
خطة الكتاب: وقف إغلاق تحت وقف الخطة، هدف +20% وأيضاً هدف +50%، 20 جلسة، بعد التكاليف.
تشخيص فقط — ما يغيّر أي رادار.
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import alpaca_data as A
import almasi_rules as AM
from backtest_runners2 import universe, first_only
from abubadr_tests import trade, outcomes, cells, DAYS


def extra(h, c, k0, pe):
    n = len(c)
    return {"mfe60": float(h[k0:k0 + 60].max() / pe - 1) if k0 + 60 <= n else np.nan}


def pumps_arr(o, h, c, v):
    avgv = pd.Series(v).rolling(20, min_periods=5).mean().shift(1).values
    top = np.maximum(o, c)
    up = (h - top) / np.maximum(c, 1e-9) * 100
    p = ((up >= 15) & (v >= 3 * np.nan_to_num(avgv, nan=np.inf))).astype(int)
    return pd.Series(p).rolling(40, min_periods=1).sum().values


def process(job):
    sym, d = job
    if d is None or len(d) < 130:
        return None
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    v20 = pd.Series(v).rolling(20).mean().values
    atr = (pd.Series((h - l) / np.maximum(c, 1e-9)).rolling(20).mean() * 100).values
    pump = pumps_arr(o, h, c, v)
    dates = [str(x.date()) for x in d.index]
    ok = lambda t: 0.5 <= c[t] <= 10 and v20[t] >= 60_000 and np.isfinite(atr[t])
    base, ev = [], []
    for t in range(120, n - 1):
        if not ok(t):
            continue
        b = outcomes(h, l, c, t + 1, c[t]); b.update(extra(h, c, t + 1, c[t]))
        b["tr"] = trade(h, l, c, t + 1, c[t], c[t] * 0.80)
        b["tr50"] = trade(h, l, c, t + 1, c[t], c[t] * 0.80, tgt=0.50)
        base.append({"t": sym, "date": dates[t], "px": c[t], "atr20": atr[t], **b})
        m60 = l[t - 59:t + 1].min()
        if c[t] > m60 * 1.45 or h[max(0, t - 180):t + 1].max() < m60 * 1.3:
            continue
        try:
            r = AM.detect(d.iloc[max(0, t - 259):t + 1], fast=True)
        except Exception:
            r = None
        if not r or r["chase"] or r["phase"] == "below":
            continue
        C = r["conds"]
        nog = pump[t] == 0
        kinds = []
        tech_d = C["held"] and C["falling"] and C["rsi"] and nog and r["near_sup"]
        if tech_d:
            kinds.append("D_prior" if r["prior"] else "D")
        if not r["prior"] and C["falling"] and r["phase"] in ("held", "swept", "testing"):
            kinds.append("N")
        if not kinds:
            continue
        stop = r["plan"]["stop"]
        e0 = {"t": sym, "date": dates[t], "px": c[t], "atr20": atr[t], "stop_dist": stop / c[t] - 1,
              "swept": r["swept"], "rsi_min": r["rsi_min"], "ma": bool(C["ma"]), "calm": bool(C["calm"]), "accum": bool(C["accum"]),
              **outcomes(h, l, c, t + 1, c[t]), **extra(h, c, t + 1, c[t])}
        e0["tr"] = trade(h, l, c, t + 1, c[t], stop)
        e0["tr50"] = trade(h, l, c, t + 1, c[t], stop, tgt=0.50)
        for k in kinds:
            ev.append({**e0, "kind": k})
    return base, ev


def collect():
    syms = sorted(universe())
    start = datetime.now(timezone.utc) - timedelta(days=DAYS)
    B, E, t0 = [], [], time.time()
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for i in range(0, len(syms), 100):
            bt = syms[i:i + 100]
            try:
                raw = A.bars(bt, "1Day", start)
            except Exception as e:
                print("bars err", repr(e)[:90], flush=True); continue
            jobs = []
            for s, dd in raw.items():
                dd = dd[["Open", "High", "Low", "Close", "Volume"]].copy()
                dd.index = pd.to_datetime(dd.index).tz_localize(None).normalize()
                jobs.append((s, dd[~dd.index.duplicated(keep="last")]))
            for r in ex.map(process, jobs, chunksize=4):
                if r:
                    B += r[0]; E += r[1]
            if (i // 100) % 10 == 0:
                print(f"  {i + 100}/{len(syms)} · أيام {len(B):,} · أحداث {len(E):,} · {round(time.time() - t0)}ث", flush=True)
    return pd.DataFrame(B), pd.DataFrame(E)


def flags(df):
    df = df.copy()
    df["h20_10"] = np.where(df.mfe10.isna(), np.nan, (df.mfe10 >= .2).astype(float))
    df["h50_20"] = np.where(df.mfe20.isna(), np.nan, (df.mfe20 >= .5).astype(float))
    df["h100_60"] = np.where(df.mfe60.isna(), np.nan, (df.mfe60 >= 1.0).astype(float))
    df["bleed"] = np.where(df.mae20.isna(), np.nan, (df.mae20 <= -.3).astype(float))
    return df


def ci(x, by):
    x = pd.Series(x).dropna()
    if len(x) < 15:
        return np.nan, np.nan
    dd = x.groupby(by.loc[x.index]).mean()
    return x.mean() * 100, 1.96 * dd.std() / max(1, len(dd)) ** .5 * 100


COLS = (("h20_10", "+20%/10ج"), ("h50_20", "+50%/20ج"), ("h100_60", "+100%/60ج"), ("bleed", "نزيف−30%"),
        ("ret20", "عائد20ج"), ("tr", "خطة+20%"), ("tr50", "خطة+50%"))


def report(g, ref, nm, mid):
    g = g[g.ret20.notna()]
    if len(g) < 25:
        print(f"\n{nm}: n={len(g)} (قليل)"); return
    print(f"\n{nm}: n={len(g):,} ({g.t.nunique()} سهم) · وسيط بُعد الوقف {g.stop_dist.median()*100:.1f}%")
    parts = []
    for col, lab in COLS:
        m, _ = ci(g[col], g.t); dm, de = ci(g[col] - g.cell.map(ref[col]), g.t)
        parts.append(f"{lab} {m:+.1f} (فرق {dm:+.1f}±{de:.1f})")
    print("   " + " · ".join(parts))
    for hn, sel in (("نص1", g.date < mid), ("نص2", g.date >= mid)):
        x = g[sel]
        a, ea = ci(x.tr - x.cell.map(ref["tr"]), x.t); r, er = ci(x.ret20 - x.cell.map(ref["ret20"]), x.t)
        b, eb = ci(x.h50_20 - x.cell.map(ref["h50_20"]), x.t)
        print(f"   └ {hn}: n={len(x)} · خطة+20% فرق {a:+.2f}±{ea:.2f} · عائد20ج فرق {r:+.2f}±{er:.2f} · +50% فرق {b:+.1f}±{eb:.1f}")


def main():
    base, ev = collect()
    os.makedirs("diag_out", exist_ok=True)
    ev.to_csv("diag_out/almasi_events.csv.gz", index=False, compression="gzip")
    qa = np.nanquantile(base.atr20, [.2, .4, .6, .8])
    base, ev = flags(cells(base, qa)), flags(cells(ev, qa))
    ref = base.groupby("cell")[[c for c, _ in COLS]].mean()
    mid = base.date.sort_values().iloc[len(base) // 2]
    print(f"\nأيام مؤهلة {len(base):,} · أسهم {base.t.nunique():,} · {base.date.min()} → {base.date.max()} · المنتصف {mid}")
    print("المرجع: " + " · ".join(f"{lab} {base[c].mean()*100:+.1f}" for c, lab in COLS))
    print("\n(الرقم ثم الفرق عن عشوائي بنفس السنة والسعر والتذبذب ± هامش 95% — كل الأرقام %)")
    names = {"D": "💎 ماسي فني (المسار كامل + ثبت + نازل + RSI≤30 + بدون قروبات + قريب من الدعم)",
             "N": "🟡 قريب فني (عند منطقة القرار: ثبت/سحب/يختبر)",
             "D_prior": "💎 فني لكن سبق له ارتفاع +50% (اللي ينشال بقرار «كلام الكتاب»)"}
    for k, nm in names.items():
        report(first_only(ev[ev.kind == k]), ref, nm, mid)
    D = first_only(ev[ev.kind == "D"])
    for lab, sel in (("💎 + سحب سيولة", D.swept), ("💎 بدون سحب (دعم ثاني)", ~D.swept), ("💎 + فوق متوسط 30/50", D.ma),
                     ("💎 + تذبذب ≤10%", D.calm), ("💎 + فوليوم تجميع", D.accum), ("💎 + RSI 23-27", D.rsi_min.between(20, 27)),
                     ("💎 كامل الفحص (فوق المتوسط + تذبذب + تجميع)", D.ma & D.calm & D.accum)):
        report(D[sel], ref, lab, mid)
    print("\nملاحظة: «فرق» = عن العشوائي المطابق. الخطط فيها التكاليف (4%/2%/1% حسب السعر).")
    print("⚠ ما انختبر: الشورت (ما عندنا تاريخ IB) · SEC/HRT · التقسيم (بيانات Alpaca معدّلة) · فريم 4 ساعات. يومي فقط.")


if __name__ == "__main__":
    main()
