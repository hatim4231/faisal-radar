"""
اختبار قاعدة «القاع الجديد» (new_low_rule.py) — طلب أبوفرح 2026-12-05 بعد EHGO (انحجب يوم 2 ديسمبر على 1.60 وطار +179% بعد يومين).
السؤال: الإشارات ✅/🟡 اللي القاعدة تنزّلها لـ «رادار» — هل نتيجتها أسوأ من اللي تمر؟
- كل أسهم Alpaca مع المشطوبة، ~3 سنين، سعر 0.5-10$، فوليوم 20 ≥ 60K، كل 3 جلسات.
- محرّكين: المطوّر (faisal_rules) والأصلي (faisal_rules_original)، الحالة الخام قبل القاعدة، والامتثال مطبّق (اللي ينزّله الامتثال ينشال).
- «محجوب» = الخام ✅/🟡 والقاعدة pending · «يمر» = الخام ✅/🟡 وما فيه قاع جديد أو الدعم الجديد صمد.
- النتايج بعد التكاليف: خطة فيصل (الهدف 1 قبل إغلاق تحت الوقف خلال 10 جلسات + عائدها) · هدف +20% ووقف الخطة 20ج ·
  +20%/10ج · +50%/20ج · +100%/20ج · نزيف (−30%) · عائد 20ج. مرجع مطابق (سنة+سعر<1+خُمس التذبذب) من كل الأيام المؤهلة.
- أول ظهور لكل سهم ومجموعة كل 10 جلسات. هامش 95% مجمّع بالسهم. نصين.
"""
import os, sys, time, random
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "faisal_original", ROOT / "diag"):
    sys.path.insert(0, str(p))
import numpy as np
import pandas as pd
import alpaca_data as A
import scanner
import faisal_rules as FR
import faisal_rules_original as FO
import new_low_rule as NL
import compliance_rule
from backtest_runners2 import universe, first_only
from abubadr_tests import COST, trade, outcomes, cells

DAYS, STEP, BUDGET = 1180, 3, 88 * 60
CFG = scanner.load_cfg()
RANK = {"ready": 3, "near": 2, "radar": 1, "no": 0}


def plan_trade(h, l, c, k0, entry, stop, t1, days):
    n = len(c)
    if not (stop and t1) or k0 + days > n:
        return np.nan, np.nan
    for k in range(k0, k0 + days):
        if h[k] >= t1:
            return 1.0, t1 / entry - 1 - COST(entry)
        if c[k] < stop:
            return 0.0, c[k] / entry - 1 - COST(entry)
    return 0.0, c[k0 + days - 1] / entry - 1 - COST(entry)


def process(job):
    sym, d = job
    if d is None or len(d) < 240:
        return [], []
    h, l, c, v = (d[k].to_numpy(float) for k in ("High", "Low", "Close", "Volume"))
    n = len(c)
    v20 = pd.Series(v).rolling(20).mean().values
    atr = (pd.Series((h - l) / np.maximum(c, 1e-9)).rolling(20).mean() * 100).values
    dates = [str(x.date()) for x in d.index]
    base, sig = [], []
    for t in range(220, n - 1, STEP):
        px = c[t]
        if not (0.5 <= px <= 10) or not (v20[t] >= 60_000) or not np.isfinite(atr[t]):
            continue
        rec = {"t": sym, "date": dates[t], "px": px, "atr20": atr[t]}
        o = outcomes(h, l, c, t + 1, px)
        base.append({**rec, **o})
        hist = d.iloc[max(0, t - 299):t + 1]
        nl = None
        try:
            nl = NL.check(hist)
        except Exception:
            pass
        for eng, mod in (("dev", FR), ("orig", FO)):
            try:
                a = mod.analyze(hist, {}, CFG)
                if not a:
                    continue
                raw = a["irtikaz"]["status"]
                if raw not in ("ready", "near"):
                    continue
                compliance_rule.apply_faisal(a, hist)
                if RANK.get(a["irtikaz"]["status"], 0) < RANK[raw]:
                    continue
            except Exception:
                continue
            p = a["plan"]
            grp = "blocked" if (nl and nl["pending"]) else "pass"
            sub = ("none" if not nl else "held" if not nl["pending"] else "today" if nl["last_is_low"] else "pending")
            hit10, pr10 = plan_trade(h, l, c, t + 1, px, p.get("stop"), p.get("t1"), 10)
            tr = trade(h, l, c, t + 1, px, p.get("stop") or px * 0.8)
            sig.append({**rec, **o, "eng": eng, "raw": raw, "grp": grp, "sub": sub, "hit10": hit10, "pr10": pr10, "tr": tr,
                        "stop_pct": (1 - (p.get("stop") or px) / px) * 100})
    return base, sig


def collect():
    syms = sorted(universe())
    random.Random(7).shuffle(syms)
    start = datetime.now(timezone.utc) - timedelta(days=DAYS)
    B, S, t0, done = [], [], time.time(), 0
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for i in range(0, len(syms), 100):
            if time.time() - t0 > BUDGET:
                print(f"⏱ وقف بميزانية الوقت بعد {done} سهم من {len(syms)}", flush=True)
                break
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
            for b, s_ in ex.map(process, jobs, chunksize=2):
                B += b; S += s_
            done += len(bt)
            print(f"  {done}/{len(syms)} · أيام {len(B):,} · إشارات {len(S):,} · {round(time.time() - t0)}ث", flush=True)
    return pd.DataFrame(B), pd.DataFrame(S)


def flags(g):
    g = g.copy()
    for nm, col, th in (("h20_10", "mfe10", .2), ("h50_20", "mfe20", .5), ("h100_20", "mfe20", 1.0)):
        g[nm] = np.where(g[col].isna(), np.nan, (g[col] >= th).astype(float))
    g["bleed"] = np.where(g.mae20.isna(), np.nan, (g.mae20 <= -.3).astype(float))
    return g


MET = [("hit10", "خطة فيصل نجحت (10ج)"), ("pr10", "عائد خطة فيصل"), ("tr", "هدف +20%/وقف الخطة"), ("h20_10", "+20% خلال 10"),
       ("h50_20", "+50% خلال 20"), ("h100_20", "+100% خلال 20"), ("bleed", "نزيف −30%"), ("ret20", "عائد 20ج")]
REFM = ["h20_10", "h50_20", "h100_20", "bleed", "ret20"]


def stat(x, by):
    x = pd.Series(x).dropna()
    if len(x) < 15:
        return np.nan, np.nan
    dd = x.groupby(by.loc[x.index]).mean()
    return x.mean() * 100, 1.96 * dd.std() / max(1, len(dd)) ** .5 * 100


def fmt(m, e):
    return "—" if not np.isfinite(m) else f"{m:+.1f} ±{e:.1f}"


def main():
    base, sig = collect()
    os.makedirs("diag_out", exist_ok=True)
    sig.to_csv("diag_out/newlow_sig.csv.gz", index=False, compression="gzip")
    base, sig = flags(base), flags(sig)
    qa = np.nanquantile(base.atr20, [.2, .4, .6, .8])
    base, sig = cells(base, qa), cells(sig, qa)
    ref = base.groupby("cell")[REFM].mean()
    mid = base.date.sort_values().iloc[len(base) // 2]
    print(f"\nأيام مؤهلة {len(base):,} · أسهم {base.t.nunique():,} · {base.date.min()} → {base.date.max()} · المنتصف {mid}")
    print("المرجع (كل الأيام): " + " · ".join(f"{k} {base[k].mean()*100:.1f}" for k in REFM))

    for eng, en in (("dev", "المطوّر"), ("orig", "الأصلي"), ("any", "أي محرك (dedup)")):
        g = sig if eng == "any" else sig[sig.eng == eng]
        if eng == "any":
            g = g.sort_values("raw").drop_duplicates(["t", "date"])
        print(f"\n================ {en} ================")
        parts = {}
        for grp, gn in (("pass", "يمر"), ("blocked", "محجوب بالقاعدة")):
            x = first_only(g[g.grp == grp].copy(), gap=10).reset_index(drop=True)
            parts[grp] = x
        for nm, sel in (("كل الإشارات", lambda x: x), ("✅ مطابق بس", lambda x: x[x.raw == "ready"])):
            print(f"\n--- {nm} ---")
            print("المقياس | يمر | محجوب | محجوب − يمر")
            P, Bk = sel(parts["pass"]), sel(parts["blocked"])
            print(f"العدد | {len(P):,} ({P.t.nunique()} سهم) | {len(Bk):,} ({Bk.t.nunique()} سهم)")
            for k, kn in MET:
                mp, ep = stat(P[k], P.t)
                mb, eb = stat(Bk[k], Bk.t)
                dif = mb - mp if np.isfinite(mp) and np.isfinite(mb) else np.nan
                print(f"{kn} | {fmt(mp, ep)} | {fmt(mb, eb)} | {fmt(dif, (ep**2 + eb**2) ** .5 if np.isfinite(dif) else np.nan)}")
            print("فرق عن المرجع المطابق (الإشارة − عشوائي بنفس الخلية):")
            for grp, X in (("يمر", P), ("محجوب", Bk)):
                out = []
                for k in REFM:
                    dx = X[k] - X.cell.map(ref[k])
                    m, e = stat(dx, X.t)
                    out.append(f"{k} {fmt(m, e)}")
                print(f"  {grp}: " + " · ".join(out))
            print("النصين (محجوب − يمر):")
            for hn, hs in (("نص1", lambda x: x[x.date < mid]), ("نص2", lambda x: x[x.date >= mid])):
                p2, b2 = hs(P), hs(Bk)
                out = []
                for k in ("hit10", "pr10", "tr", "h50_20", "bleed", "ret20"):
                    mp, ep = stat(p2[k], p2.t); mb, eb = stat(b2[k], b2.t)
                    out.append(f"{k} {fmt(mb - mp, (ep**2 + eb**2) ** .5) if np.isfinite(mp) and np.isfinite(mb) else '—'}")
                print(f"  {hn} (يمر {len(p2)} · محجوب {len(b2)}): " + " · ".join(out))
        if eng == "any":
            Bk = parts["blocked"]
            print("\nداخل المحجوب حسب السبب:")
            for s_, sn in (("today", "آخر شمعة هي القاع"), ("pending", "قاع جديد وما كمل التماسك/الاختبارين")):
                X = Bk[Bk["sub"] == s_]
                print(f"  {sn} n={len(X)}: " + " · ".join(f"{k} {fmt(*stat(X[k], X.t))}" for k in ("hit10", "pr10", "tr", "h50_20", "bleed", "ret20")))
            P = parts["pass"]
            for s_, sn in (("none", "يمر — ما فيه قاع جديد"), ("held", "يمر — الدعم الجديد صمد")):
                X = P[P["sub"] == s_]
                print(f"  {sn} n={len(X)}: " + " · ".join(f"{k} {fmt(*stat(X[k], X.t))}" for k in ("hit10", "pr10", "tr", "h50_20", "bleed", "ret20")))
            print(f"\nبعد الوقف (وسيط): يمر {P.stop_pct.median():.1f}% · محجوب {Bk.stop_pct.median():.1f}%")


if __name__ == "__main__":
    main()
