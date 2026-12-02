"""
دراسة سهم (DATA_RUN = الرمز، افتراضي JEM): شارته، القفزات، شموع الساعة آخر 8 أيام، ومعلومات ياهو/IB/SEC،
وحالة كل رادار عندنا يوم بيوم آخر 45 جلسة قبل القفزة (تشخيص فقط).
"""
import json, os, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "faisal_original", ROOT / "abdullah", ROOT / "accumulation"):
    sys.path.insert(0, str(p))
import numpy as np, pandas as pd
import alpaca_data as A, scanner
import faisal_rules as FR, faisal_rules_original as FO, abdullah_rules as AR, accum_rules as ACC
import runners as RN, hunt as HU, revsplit as RV, rahib as RB, highrisk as HR, delist as DL, irtikaz_naif as IN

T = (os.environ.get("DATA_RUN") or "JEM").strip().upper()
cfg = scanner.load_cfg()
cfg_abd = json.loads((ROOT / "abdullah" / "config.json").read_text(encoding="utf-8"))
U = cfg["universe"]

def safe(fn):
    try:
        return fn()
    except Exception as e:
        return f"خطأ {repr(e)[:60]}"

def main():
    d = A.daily([T], days=800).get(T)
    if d is None or d.empty:
        print("ما فيه بيانات Alpaca"); return
    print(f"{T}: {d.index[0].date()} → {d.index[-1].date()} ({len(d)} جلسة)")
    spl = safe(lambda: A.splits([T], datetime.now(timezone.utc) - timedelta(days=800)).get(T))
    print("التقسيمات:", spl)
    inf = scanner.get_info([T], cfg).get(T) or {}
    print("ياهو:", {k: inf.get(k) for k in ("shortName", "longName", "country", "sector", "industry", "marketCap", "floatShares",
                                           "sharesOutstanding", "sharesShort", "heldPercentInsiders", "averageVolume")})
    ib = safe(scanner.load_ib_short)
    print("IB:", ib.get(T) if isinstance(ib, dict) else ib)
    m = d.resample("ME").agg({"High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    print("\nشهري (أعلى/أدنى/إغلاق/فوليوم):")
    for ix, r in m.tail(18).iterrows():
        print(f"  {ix:%Y-%m}: {r.High:.3f} / {r.Low:.3f} / {r.Close:.3f} / {r.Volume:,.0f}")
    jump = d["High"] / d["Close"].shift(1)
    print("\nأكبر قفزات (أعلى÷إغلاق أمس):")
    for ix, j in jump.sort_values(ascending=False).head(12).items():
        i = d.index.get_loc(ix)
        print(f"  {ix.date()}: ×{j:.2f} · إغلاق أمس {d.Close.iloc[i-1]:.3f} · فتح {d.Open.iloc[i]:.3f} · أعلى {d.High.iloc[i]:.3f} · إغلاق {d.Close.iloc[i]:.3f} · فوليوم {d.Volume.iloc[i]:,.0f}")
    print("\nيومي آخر 45 جلسة:")
    for ix, r in d.tail(45).iterrows():
        print(f"  {ix.date()} {r.Open:.3f}/{r.High:.3f}/{r.Low:.3f}/{r.Close:.3f} {r.Volume:,.0f}")
    hb = safe(lambda: A.bars([T], "1Hour", datetime.now(timezone.utc) - timedelta(days=9)).get(T))
    if isinstance(hb, pd.DataFrame):
        ses = A.session_of(hb.index)
        print("\nشموع الساعة آخر 9 أيام (نيويورك):")
        for ix, r in hb.iterrows():
            print(f"  {ix:%m-%d %H:%M} {ses.loc[ix]:>3} {r.Open:.3f}/{r.High:.3f}/{r.Low:.3f}/{r.Close:.3f} {r.Volume:,.0f}")
    hf = safe(lambda: HR.features(d))
    print("\nالرادارات يوم بيوم (البيانات لين ذاك اليوم):")
    for k in range(min(45, len(d) - 260), -1, -1):
        dc = d.iloc[:len(d) - k].copy()
        px = float(dc.Close.iloc[-1]); av = float(dc.Volume.tail(30).mean())
        out = [f"{dc.index[-1].date()} {px:.3f} فوليوم30 {av/1e3:.0f}K سعر{'✅' if U['min_price'] <= px <= U['max_price'] else '❌'} فوليوم{'✅' if av >= U['min_avg_volume'] else '❌'}"]
        def fr():
            a = FR.analyze(dc, dict(inf), cfg); I = a["irtikaz"] if a else None
            return f"المطوّر {I['status']} {I['score']:.0f}" if I else "المطوّر -"
        out.append(safe(fr))
        out.append(safe(lambda: (lambda a: f"الأصلي {a['irtikaz']['status']} {a['irtikaz']['score']:.0f}" if a else "الأصلي -")(FO.analyze(dc, dict(inf), cfg))))
        out.append(safe(lambda: (lambda a: f"عبدالله {a['status']}" if a else "عبدالله -")(AR.analyze(dc, dict(inf), cfg_abd, None))))
        out.append(safe(lambda: (lambda a: f"تجميع {a['status']} {a.get('score',0):.0f}" if a else "تجميع -")(ACC.analyze(dc, dict(inf), cfg, None))))
        out.append(safe(lambda: (lambda r: f"طيارات {r['status']}/{r['level']}" if r else "طيارات -")(RN.detect(dc))))
        out.append(safe(lambda: (lambda r: f"صيد {r['status']}" if r else "صيد -")(HU.detect(dc, dict(inf)))))
        out.append(safe(lambda: (lambda r: f"تقسيم {r['status']}" if r else "تقسيم -")(RV.detect(dc, dict(inf)))))
        out.append(safe(lambda: (lambda r: f"رهيب {r['status']}" if r else "رهيب -")(RB.detect(dc, dict(inf), cfg))))
        out.append(safe(lambda: (lambda r: f"ارتكاز {'أساسي' if r['core'] else '-'} RSI{r['rsi']}" if r else "ارتكاز -")(IN.detect(dc, spl if isinstance(spl, list) else None))))
        if isinstance(hf, pd.DataFrame):
            out.append(safe(lambda: (lambda s: f"🧨 انفجار {s['p']*100:.1f}% 🩸 {s['pb']*100:.0f}%" if s else "-")(HR.score(hf.iloc[len(d) - k - 1]))))
        print("  " + " | ".join(out))
    print("\nالشطب الحين:", safe(lambda: DL.assess(d)))
    print("الطيارات الحين (تفصيل):", safe(lambda: RN.detect(d)))

if __name__ == "__main__":
    main()
