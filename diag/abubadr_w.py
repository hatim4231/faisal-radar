"""
اختبار «الدخول الآمن» من مقطع أبو بدر (طلب أبوفرح 2026-12-05: «ابغى تطبق النقطة الثانية» ← «اختبرها أول»):
  «الأحسن تدخل بعد ما يسحب السيولة ويثبت على الدعم، أو بعد نموذج W (القاع الثاني)».
البيانات والمرجع نفس diag/abubadr_tests.py: كل أسهم Alpaca مع المشطوبة ~3 سنين، يومي، 0.5-10$، فوليوم 20 ≥ 60K،
مرجع = كل الأيام المؤهلة بنفس السنة + فئة السعر + شريحة التذبذب (دخول بالإغلاق)، أول ظهور كل 20 جلسة، هامش 95% مجمّع بالسهم، نصين.
خطة التداول: هدف +20% من الدخول، وقف إغلاق تحت (القاع × 0.90)، أقصى 20 جلسة (الوقف قبل الهدف نفس اليوم).
S) سحب سيولة + ثبات: الدعم S = أدنى سعر بآخر 60 جلسة قبل اليوم. يوم السحب t: أدنى سعر < S والإغلاق ≥ S (ذيل تحت الدعم ورجع فوقه).
   الثبات: كل إغلاقات k جلسات بعده ≥ S (k = 3 أو 5) ← دخول بإغلاق t+k. (للمقارنة: دخول فوري بإغلاق يوم السحب.)
W) القاع الثاني: القاع الأول L1 = أدنى سعر بنافذة 8-60 جلسة قبل القاع الثاني (قاع محوري ±5)، قمة بينهم M ≥ +10% فوق القاعين،
   القاع الثاني L2 بين L1×0.97 و L1×1.10 (قاع مساوي أو أعلى شوي)، وما نزل تحته 3 جلسات ← دخول بإغلاق اليوم الثالث بعده.
   (للمقارنة: الدخول الكلاسيكي = أول إغلاق فوق القمة M خلال 20 جلسة.) الوقف إغلاق تحت L2×0.90.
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
from backtest_runners2 import universe, first_only
from abubadr_tests import trade, outcomes, cells, DAYS


def process(job):
    sym, d = job
    if d is None or len(d) < 130:
        return None
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    v20 = pd.Series(v).rolling(20).mean().values
    atr = (pd.Series((h - l) / np.maximum(c, 1e-9)).rolling(20).mean() * 100).values
    dates = [str(x.date()) for x in d.index]
    ok = lambda t: 0.5 <= c[t] <= 10 and v20[t] >= 60_000 and np.isfinite(atr[t])
    base, ev = [], []

    def add(kind, t_sig, k_entry, stop_lvl, extra=None):
        if k_entry >= n - 1 or not ok(k_entry):
            return
        pe = c[k_entry]
        e = {"t": sym, "date": dates[k_entry], "px": pe, "atr20": atr[k_entry], "kind": kind,
             "stop_dist": stop_lvl / pe - 1, **outcomes(h, l, c, k_entry + 1, pe)}
        e["tr"] = trade(h, l, c, k_entry + 1, pe, stop_lvl)
        if extra:
            e.update(extra)
        ev.append(e)

    for t in range(61, n - 1):
        if ok(t):
            b = outcomes(h, l, c, t + 1, c[t])
            b["tr"] = trade(h, l, c, t + 1, c[t], c[t] * 0.80)
            base.append({"t": sym, "date": dates[t], "px": c[t], "atr20": atr[t], **b})
        # ---------- S: سحب سيولة + ثبات ----------
        S = l[t - 60:t].min()
        if l[t] < S <= c[t]:
            stop = l[t] * 0.90
            add("S0", t, t, stop)
            for k in (3, 5):
                if t + k < n and c[t + 1:t + k + 1].min() >= S:
                    add(f"S{k}", t, t + k, stop)
        # ---------- W: القاع الثاني ----------
        j2 = t - 3
        if j2 >= 70 and l[j2] == l[j2 - 5:t + 1].min():
            lo, hi = j2 - 60, j2 - 8
            j1 = lo + int(np.argmin(l[lo:hi + 1]))
            L1, L2 = l[j1], l[j2]
            if lo < j1 < hi and l[j1] <= l[max(0, j1 - 5):j1 + 6].min() and L1 * 0.97 <= L2 <= L1 * 1.10:
                M = h[j1:j2 + 1].max()
                if M >= max(L1, L2) * 1.10 and c[j2:t + 1].max() < M:
                    stop = L2 * 0.90
                    add("W2", j2, t, stop, {"w_depth": M / L2 - 1, "w_gap": j2 - j1})
                    f = next((k for k in range(t + 1, min(t + 21, n)) if c[k] > M), None)
                    if f is not None:
                        add("WN", j2, f, stop)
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
    df["bleed"] = np.where(df.mae20.isna(), np.nan, (df.mae20 <= -.3).astype(float))
    return df


def ci(x, by):
    x = pd.Series(x).dropna()
    if len(x) < 15:
        return np.nan, np.nan
    dd = x.groupby(by.loc[x.index]).mean()
    return x.mean() * 100, 1.96 * dd.std() / max(1, len(dd)) ** .5 * 100


def main():
    base, ev = collect()
    os.makedirs("diag_out", exist_ok=True)
    ev.to_csv("diag_out/abubadr_w_events.csv.gz", index=False, compression="gzip")
    qa = np.nanquantile(base.atr20, [.2, .4, .6, .8])
    base, ev = flags(cells(base, qa)), flags(cells(ev, qa))
    ref = base.groupby("cell")[["h20_10", "bleed", "ret10", "ret20", "tr"]].mean()
    mid = base.date.sort_values().iloc[len(base) // 2]
    print(f"\nأيام مؤهلة {len(base):,} · أسهم {base.t.nunique():,} · {base.date.min()} → {base.date.max()} · المنتصف {mid}")
    print(f"المرجع: +20%/10ج {base.h20_10.mean()*100:.1f}% · نزيف {base.bleed.mean()*100:.1f}% · عائد 10ج {base.ret10.mean()*100:+.2f}% · 20ج {base.ret20.mean()*100:+.2f}% · خطة (+20/−20) {base.tr.mean()*100:+.2f}%")
    print("\n(الرقم ثم الفرق عن عشوائي بنفس السنة والسعر والتذبذب ± هامش 95% — كل الأرقام %)")
    names = {"S0": "سحب سيولة — دخول فوري بإغلاق يوم السحب",
             "S3": "سحب سيولة + ثبات 3 جلسات فوق الدعم",
             "S5": "سحب سيولة + ثبات 5 جلسات فوق الدعم",
             "W2": "W — دخول عند القاع الثاني (بعد 3 جلسات)",
             "WN": "W — دخول كلاسيكي بعد اختراق القمة الوسطى"}
    for k, nm in names.items():
        g = first_only(ev[ev.kind == k])
        g = g[g.ret20.notna()]
        if len(g) < 25:
            print(f"\n{nm}: n={len(g)} (قليل)"); continue
        print(f"\n{nm}: n={len(g):,} ({g.t.nunique()} سهم) · وسيط بُعد الوقف {g.stop_dist.median()*100:.1f}%")
        parts = []
        for col, lab in (("h20_10", "+20%/10ج"), ("bleed", "نزيف−30%"), ("ret10", "عائد10ج"), ("ret20", "عائد20ج"), ("tr", "خطة")):
            m, _ = ci(g[col], g.t); dm, de = ci(g[col] - g.cell.map(ref[col]), g.t)
            parts.append(f"{lab} {m:+.1f} (فرق {dm:+.1f}±{de:.1f})")
        print("   " + " · ".join(parts))
        for hn, sel in (("نص1", g.date < mid), ("نص2", g.date >= mid)):
            x = g[sel]
            a, ea = ci(x.tr - x.cell.map(ref["tr"]), x.t); r, er = ci(x.ret20 - x.cell.map(ref["ret20"]), x.t)
            print(f"   └ {hn}: n={len(x)} · خطة فرق {a:+.2f}±{ea:.2f} · عائد20ج فرق {r:+.2f}±{er:.2f}")
    # مقارنة مباشرة: الثبات مقابل الدخول الفوري، والقاع الثاني مقابل الاختراق (نفس الأحداث قدر الإمكان)
    print("\nملاحظة: «فرق» = عن العشوائي المطابق. الصفقة بالخطة فيها التكاليف (4%/2%/1% حسب السعر).")
    print("⚠ تشخيص: يومي فقط (أبو بدر يحلل W على 4 ساعات أيضاً) · بيانات Alpaca معدّلة للتقسيم.")


if __name__ == "__main__":
    main()
