"""
اختبار قاعدتين من مقطع أبو بدر «سؤال وجواب» (طلب أبوفرح 2026-12-05):
  T2) «المقاومة المخترقة تصير دعم و(لازم) يرجع يختبرها» — كم مرة يرجع؟ والدخول عند إعادة الاختبار (Limit) أحسن من الدخول بعد الاختراق مباشرة؟
  T3) «لا تدخل إلا بعد قاع حقيقي بجسم شمعة — الذيل لحاله ما يكفي» — قاع بجسم مقابل قاع بذيل (سحب سيولة).
البيانات: كل أسهم Alpaca مع المشطوبة ~3 سنين، يومي، سعر 0.5-10$، فوليوم 20 ≥ 60 ألف. التكاليف ذهاب وعودة حسب السعر (4%/2%/1%).
المرجع = كل الأيام المؤهلة بنفس السنة + فئة السعر + شريحة التذبذب (دخول بالإغلاق). أول ظهور كل 20 جلسة للسهم. هامش 95% مجمّع بالسهم. نصين بالتاريخ.
T2 تعريفات:
  قمة محورية j = أعلى سعر ضمن ±5 جلسات (تنعرف بعد 5 جلسات). المقاومة R = أحدث قمة محورية خلال 6-60 جلسة قبل، ما أغلق فوقها أحد بعدها.
  الاختراق يوم b: إغلاق > R×1.02 وإغلاق أمس ≤ R.
  A = شراء بإغلاق يوم الاختراق. B = أمر Limit عند R×1.02 خلال 10 جلسات بعد الاختراق (التنفيذ = الأقل من الافتتاح والحد).
  خطة التداول للاثنين: هدف +20% من الدخول، وقف إغلاق تحت R×0.90، أقصى 20 جلسة (الوقف والهدف نفس اليوم = وقف).
T3 تعريفات:
  الدعم S = أدنى سعر بآخر 60 جلسة قبل اليوم. القاع يوم t: أدنى سعر < S.
  «ذيل» = جسم الشمعة (الأقل من الافتتاح والإغلاق) فوق S (كسر بذيل بس ورجع = سحب سيولة). «جسم» = الجسم تحت S.
  التأكيد: ما نزل تحت قاع يوم t خلال 3 جلسات ← دخول بإغلاق t+3. (وكمان دخول فوري بإغلاق t للمقارنة.)
  خطة التداول: هدف +20%، وقف إغلاق تحت قاع t ×0.90، أقصى 20 جلسة.
فحص المنهج على مسارات عشوائية حقيقية (26 خطوة باليوم): B−A على نفس الاختراقات −0.5±0.5 · جسم−ذيل +0.6±1.6 (= صفر، المنهج نظيف).
تشخيص فقط — يومي (أبو بدر يحلل على 4 ساعات أيضاً؛ هنا اليومي بس).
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

DAYS = 1180
COST = lambda p: 0.04 if p < 1 else (0.02 if p < 5 else 0.01)
H = 20


def trade(h, l, c, k0, entry, stop_close, tgt=0.20):
    """من الجلسة k0 (أول جلسة بعد الدخول) لمدة H: هدف +20% أو إغلاق تحت الوقف، وإلا إغلاق آخر جلسة. يرجع العائد الصافي أو nan."""
    n = len(c)
    if k0 + H > n:
        return np.nan
    T = entry * (1 + tgt)
    for k in range(k0, k0 + H):
        stop = c[k] < stop_close
        if stop:
            return c[k] / entry - 1 - COST(entry)
        if h[k] >= T:
            return tgt - COST(entry)
    return c[k0 + H - 1] / entry - 1 - COST(entry)


def outcomes(h, l, c, k0, entry):
    n = len(c)
    r = {}
    r["mfe10"] = float(h[k0:k0 + 10].max() / entry - 1) if k0 + 10 <= n else np.nan
    r["mfe20"] = float(h[k0:k0 + 20].max() / entry - 1) if k0 + 20 <= n else np.nan
    r["mae20"] = float(l[k0:k0 + 20].min() / entry - 1) if k0 + 20 <= n else np.nan
    r["ret10"] = float(c[k0 + 9] / entry - 1 - COST(entry)) if k0 + 10 <= n else np.nan
    r["ret20"] = float(c[k0 + 19] / entry - 1 - COST(entry)) if k0 + 20 <= n else np.nan
    return r


def process(job):
    sym, d = job
    if d is None or len(d) < 120:
        return None
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    v20 = pd.Series(v).rolling(20).mean().values
    atr = (pd.Series((h - l) / np.maximum(c, 1e-9)).rolling(20).mean() * 100).values
    piv = np.zeros(n, bool)
    for j in range(5, n - 5):
        if h[j] == h[j - 5:j + 6].max():
            piv[j] = True
    bodylo = np.minimum(o, c)
    base, t2, t3 = [], [], []
    dates = [str(x.date()) for x in d.index]
    for t in range(61, n - 1):
        px = c[t]
        if not (0.5 <= px <= 10) or not (v20[t] >= 60_000) or not np.isfinite(atr[t]):
            continue
        rec = {"t": sym, "date": dates[t], "px": px, "atr20": atr[t]}
        # المرجع: دخول بالإغلاق كل يوم مؤهل
        b = outcomes(h, l, c, t + 1, px)
        b["tr"] = trade(h, l, c, t + 1, px, px * 0.80)   # مرجع الخطة: وقف إغلاق −20% (قريب من متوسط بعد الوقف بالقاعدتين)
        base.append({**rec, **b})
        # ---------- T2 الاختراق ----------
        R = None
        for j in range(t - 6, max(t - 61, 4), -1):
            if piv[j] and (j + 5) <= t - 1:
                if c[j + 1:t].max(initial=-1) <= h[j]:
                    R = h[j]
                break
        if R and c[t] > R * 1.02 and c[t - 1] <= R and c[t] <= R * 1.5:
            e = {**rec, "R": R, "brk": c[t] / R - 1}
            L = R * 1.02
            stopc = R * 0.90
            win = range(t + 1, min(t + 11, n))
            e["touch"] = bool(len(win) == 10 and l[t + 1:t + 11].min() <= L) if t + 11 <= n else np.nan
            e["hold"] = (bool(c[t + 1:t + 11].min() >= R * 0.97) if t + 11 <= n else np.nan)
            a = outcomes(h, l, c, t + 1, px)
            e.update({"A_" + k: v_ for k, v_ in a.items()})
            e["A_tr"] = trade(h, l, c, t + 1, px, stopc)
            f = next((k for k in win if l[k] <= L * 0.99), None)   # محافظ: لازم السعر يتعدى الحد بـ 1% عشان نحسبه انملأ
            e["filled"] = f is not None
            if f is not None:
                pb = min(o[f], L)
                bb = outcomes(h, l, c, f + 1, pb)
                # يوم التنفيذ نفسه: الإغلاق تحت الوقف = وقف
                if c[f] < stopc:
                    bt = c[f] / pb - 1 - COST(pb)
                else:
                    bt = trade(h, l, c, f + 1, pb, stopc)
                e.update({"B_" + k: v_ for k, v_ in bb.items()})
                e["B_tr"] = bt
                e["B_disc"] = pb / px - 1
            t2.append(e)
        # ---------- T3 القاع ----------
        S = l[t - 60:t].min()
        if l[t] < S and t + 4 <= n:
            kind = "wick" if bodylo[t] >= S else "body"
            e = {**rec, "kind": kind, "depth": l[t] / S - 1}
            stopc = l[t] * 0.90
            im = outcomes(h, l, c, t + 1, px)
            e.update({"I_" + k: v_ for k, v_ in im.items()})
            e["I_tr"] = trade(h, l, c, t + 1, px, stopc)
            conf = l[t + 1:t + 4].min() >= l[t]
            e["conf"] = bool(conf)
            if conf:
                k3 = t + 3
                pc = c[k3]
                cm = outcomes(h, l, c, k3 + 1, pc)
                e.update({"C_" + k: v_ for k, v_ in cm.items()})
                e["C_tr"] = trade(h, l, c, k3 + 1, pc, stopc)
            t3.append(e)
    return base, t2, t3


def collect():
    syms = sorted(universe())
    start = datetime.now(timezone.utc) - timedelta(days=DAYS)
    B, T2, T3, t0 = [], [], [], time.time()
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
                    B += r[0]; T2 += r[1]; T3 += r[2]
            if (i // 100) % 10 == 0:
                print(f"  {i + 100}/{len(syms)} · أيام {len(B):,} · اختراقات {len(T2):,} · قيعان {len(T3):,} · {round(time.time() - t0)}ث", flush=True)
    return pd.DataFrame(B), pd.DataFrame(T2), pd.DataFrame(T3)


def cells(df, qa):
    df = df.copy()
    df["cell"] = df.date.str[:4] + "|" + (df.px < 1).astype(str) + "|" + pd.Series(np.searchsorted(qa, df.atr20.values), index=df.index).astype(str)
    return df


def main():
    base, t2, t3 = collect()
    os.makedirs("diag_out", exist_ok=True)
    for nm, x in (("base", base), ("t2", t2), ("t3", t3)):
        x.to_csv(f"diag_out/abubadr_{nm}.csv.gz", index=False, compression="gzip")
    qa = np.nanquantile(base.atr20, [.2, .4, .6, .8])
    base = cells(base, qa)
    for c_ in ("mfe10", "mfe20", "mae20"):
        pass
    base["h20_10"] = np.where(base.mfe10.isna(), np.nan, (base.mfe10 >= .2).astype(float))
    base["h50_20"] = np.where(base.mfe20.isna(), np.nan, (base.mfe20 >= .5).astype(float))
    base["bleed"] = np.where(base.mae20.isna(), np.nan, (base.mae20 <= -.3).astype(float))
    ref = base.groupby("cell")[["h20_10", "h50_20", "bleed", "ret10", "ret20", "tr"]].mean()
    mid = base.date.sort_values().iloc[len(base) // 2]
    print(f"\nأيام مؤهلة {len(base):,} · أسهم {base.t.nunique():,} · {base.date.min()} → {base.date.max()} · المنتصف {mid}")
    print(f"المرجع (كل الأيام): +20%/10ج {base.h20_10.mean()*100:.1f}% · نزيف {base.bleed.mean()*100:.1f}% · عائد 10ج {base.ret10.mean()*100:+.2f}% · 20ج {base.ret20.mean()*100:+.2f}% · خطة (+20/−20) {base.tr.mean()*100:+.2f}%")

    def add(g, pre):
        g = g.copy()
        g[pre + "h20_10"] = np.where(g[pre + "mfe10"].isna(), np.nan, (g[pre + "mfe10"] >= .2).astype(float))
        g[pre + "h50_20"] = np.where(g[pre + "mfe20"].isna(), np.nan, (g[pre + "mfe20"] >= .5).astype(float))
        g[pre + "bleed"] = np.where(g[pre + "mae20"].isna(), np.nan, (g[pre + "mae20"] <= -.3).astype(float))
        return g

    def ci(x, by):
        x = pd.Series(x).dropna()
        if len(x) < 15:
            return np.nan, np.nan
        dd = x.groupby(by.loc[x.index]).mean()
        return x.mean() * 100, 1.96 * dd.std() / max(1, len(dd)) ** .5 * 100

    def show(g, pre, title, vs_ref=True):
        g = g[g[pre + "ret20"].notna()] if pre + "ret20" in g else g
        if len(g) < 25:
            print(f"  {title:<44} n={len(g)} (قليل)"); return
        parts = []
        for k, lab in (("h20_10", "+20%/10ج"), ("bleed", "نزيف−30%"), ("ret10", "عائد10ج"), ("ret20", "عائد20ج"), ("tr", "خطة")):
            col = pre + k
            m, e = ci(g[col], g.t)
            if vs_ref and k in ref.columns:
                rb = g.cell.map(ref[k])
                dm, de = ci(g[col] - rb, g.t)
                parts.append(f"{lab} {m:+.1f} (فرق {dm:+.1f}±{de:.1f})")
            else:
                parts.append(f"{lab} {m:+.1f}±{e:.1f}")
        print(f"  {title:<44} n={len(g):>5} ({g.t.nunique()} سهم)\n      " + " · ".join(parts))

    # ================= T2 =================
    t2 = first_only(cells(t2, qa))
    t2 = add(add(t2, "A_"), "B_") if "B_mfe10" in t2 else add(t2, "A_")
    print("\n================ T2: المقاومة المخترقة — يرجع يختبرها؟ ================")
    print(f"اختراقات (أول ظهور): {len(t2):,} · {t2.t.nunique():,} سهم · وسيط الاختراق فوق المقاومة {t2.brk.median()*100:.1f}%")
    tt = t2[t2.touch.notna()]
    print(f"رجع لمس المقاومة (≤ R+2%) خلال 10 جلسات: {tt.touch.astype(float).mean()*100:.1f}%  · رجع وثبت (ما أغلق تحت R−3%): {(tt.touch.astype(bool) & tt.hold.astype(bool)).mean()*100:.1f}%  · ما رجع أبداً: {(1-tt.touch.astype(float).mean())*100:.1f}%")
    print(f"أمر Limit عند R+2% انملأ: {t2.filled.mean()*100:.1f}% · وسيط الخصم عن سعر الاختراق {t2.B_disc.median()*100:.1f}%")
    print("\n(الأرقام %، والفرق = عن عشوائي بنفس السنة وفئة السعر والتذبذب، دخول بالإغلاق)")
    show(t2, "A_", "A) شراء بإغلاق الاختراق — كل الاختراقات")
    f_ = t2[t2.filled]
    show(f_, "A_", "A) شراء بالاختراق — بس اللي رجعت (انملأ B)")
    show(f_, "B_", "B) Limit عند إعادة الاختبار — اللي انملأت")
    show(t2[~t2.filled], "A_", "A) اللي ما رجعت (فاتت على B)")
    # مقارنة الاستراتيجيتين على نفس الاختراقات: B = عائد الصفقة لو انملأ، وإلا صفر (كاش)
    m = t2[t2.A_tr.notna()].copy()
    m["B_or0"] = np.where(m.filled, m.B_tr, 0.0)
    m = m[m.B_or0.notna()]
    dA, eA = ci(m.A_tr, m.t); dB, eB = ci(m.B_or0, m.t); dd, ed = ci(m.B_or0 - m.A_tr, m.t)
    print(f"\n  نفس الاختراقات (n={len(m)}): خطة A {dA:+.2f}±{eA:.2f} · خطة B (صفر إذا ما انملأ) {dB:+.2f}±{eB:.2f} · الفرق B−A {dd:+.2f}±{ed:.2f}")
    mm = m[m.filled]
    d2, e2 = ci(mm.B_tr - mm.A_tr, mm.t)
    print(f"  بس اللي انملأت (n={len(mm)}): B−A للصفقة {d2:+.2f}±{e2:.2f}  ⚠ ميكانيكي (شراء أرخص بنفس المسار) — على مسار عشوائي حقيقي طلع +2.1، فهذا مو أفضلية")
    for nm, sel in (("نص1", m.date < mid), ("نص2", m.date >= mid)):
        g = m[sel]
        a_, _ = ci(g.A_tr, g.t); b_, _ = ci(g.B_or0, g.t); x_, ex_ = ci(g.B_or0 - g.A_tr, g.t)
        print(f"   └ {nm}: n={len(g)} · A {a_:+.2f} · B {b_:+.2f} · B−A {x_:+.2f}±{ex_:.2f}")

    # ================= T3 =================
    t3 = cells(t3, qa)
    print("\n================ T3: قاع بجسم شمعة مقابل قاع بذيل (سحب سيولة) ================")
    for kind, lab in (("body", "جسم تحت الدعم"), ("wick", "ذيل بس (سحب سيولة)")):
        g = first_only(t3[t3.kind == kind])
        g = add(g, "I_")
        print(f"\n— {lab}: {len(g):,} قاع · {g.t.nunique()} سهم · وسيط العمق تحت الدعم {g.depth.median()*100:.1f}% · تأكد (ما نزل 3 جلسات) {g.conf.mean()*100:.0f}%")
        show(g, "I_", "دخول فوري بإغلاق يوم القاع")
        gc = add(g[g.conf], "C_")
        show(gc, "C_", "دخول بعد التأكيد (إغلاق اليوم الثالث)")
        for nm, sel in (("نص1", gc.date < mid), ("نص2", gc.date >= mid)):
            x = gc[sel]
            rb = x.cell.map(ref["tr"]); a_, e_ = ci(x.C_tr - rb, x.t); r_, er = ci(x.C_ret20 - x.cell.map(ref["ret20"]), x.t)
            print(f"   └ {nm}: n={len(x)} · خطة (فرق عن المرجع) {a_:+.2f}±{e_:.2f} · عائد20ج فرق {r_:+.2f}±{er:.2f}")
    # الفرق المباشر جسم − ذيل (بعد التأكيد)
    gb = first_only(t3[(t3.kind == "body") & t3.conf]); gw = first_only(t3[(t3.kind == "wick") & t3.conf])
    for col, lab in (("C_tr", "خطة"), ("C_ret20", "عائد 20ج")):
        xb, xw = gb[col].dropna(), gw[col].dropna()
        se = (xb.groupby(gb.t).mean().std() ** 2 / max(1, gb.t.nunique()) + xw.groupby(gw.t).mean().std() ** 2 / max(1, gw.t.nunique())) ** .5
        print(f"\n  جسم − ذيل ({lab}، بعد التأكيد): {(xb.mean()-xw.mean())*100:+.2f} ± {1.96*se*100:.2f}")
    print("\n⚠ تشخيص: يومي فقط · بيانات Alpaca معدّلة للتقسيم · التكاليف تقريبية · الخطة: هدف +20% ووقف إغلاق (الوقف قبل الهدف نفس اليوم).")


if __name__ == "__main__":
    main()
