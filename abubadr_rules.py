"""
🎙 كاشف «رادار أبو بدر» — يطبق توصيات المقاطع الثلاثة (دردشة عامة · استكمال · سؤال وجواب) اللي تنحسب من الشارت اليومي.
طلب أبوفرح (2026-12-10): «سوي لي رادار تطبق فيها التوصيات في الثلاث ملفات».

قائمة الفحص (كل شرط له تعريف رقمي — كلامه «ثبت» و«قاع حقيقي» حكم بالعين، فهذي ترجمتنا له):
  ⚓ ارتكازه     : خلال آخر 40 جلسة كان السعر تحت المتوسطات 20 و30 و50 كلها وعمل قاع 90 جلسة، ورجع وثبت فوق متوسط 20 أو 30 (آخر جلستين)
                  والسعر ما يبعد عن المتوسط أكثر من 12%.
  📉 تشبّع بيعي  : أدنى RSI14 بآخر 30 جلسة ≤ 30 (هو يقول «حول 20»).
  🕯 قاع بجسم شمعة: أدنى جسم شمعة (أقل من الافتتاح والإغلاق) بآخر 30 جلسة ضمن 4% من أدنى سعر — مو ذيل بس.
  🛡 دخول آمن    : سحب سيولة وثبت 3+ جلسات، أو القاع الثاني لـ W (نفس كاشف رادار المراقبة watch_rules).
  🔁 اختبار المقاومة المخترقة: أغلق فوق مقاومة 70 جلسة خلال آخر 15 جلسة، ورجع لمسها (ضمن 5%) وما أغلق تحتها بأكثر من 3%.
  📊 نقطة تجميع  : متوسط فوليوم آخر 10 جلسات ≥ 1.5× الـ 50 اللي قبلها، والسعر ما تحرك أكثر من 15%.
  ✂ تقسيم عكسي  : خلال آخر سنة (+ منطقة «رأس شمعة التقسيم ÷ 2» من split_rule لو تنطبق).
  🚫 لا تطارد    : ما صعد +25% خلال 5 جلسات ولا +40% من قاع 10 جلسات («الطلوع التدريجي يرهق»). اللي يطارد ينشال.
  (الشورت ≤ 50 ألف · HRT مو من الملاك · ما فيه طرح SEC — تنفحص بالماسح.)
الخطة (كلامه): Limit عند الدعم (لا تشتري من العرض) · الوقف ~10% تحت الدعم · بيع النص عند +15% · الباقي +20% وارفع الوقف لسعر دخولك.
⚠ دراساتنا لقواعده (diag/abubadr_tests.py و abubadr_w.py): ولا وحدة أحسن من الدخول العشوائي بعد التكاليف. قائمة مراقبة بس.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from faisal_rules import rsi
import watch_rules as WR

T1, T2, STOP = 0.15, 0.20, 0.10


def _irtikaz(c, l, m20, m30, m50):
    n = len(c)
    # قاع حقيقي: أدنى سعر بآخر 40 جلسة = أدنى سعر 90 جلسة (رجع من القاع)
    if l[n - 40:].min() > l[n - 90:].min() * 1.001:
        return None
    below = [(c[k] < m20[k]) and (c[k] < m30[k]) and (c[k] < m50[k]) for k in range(n - 40, n - 2)]
    if not any(below):
        return None
    held = []
    for nm, m in (("20", m20), ("30", m30)):
        if c[-1] > m[-1] and c[-2] > m[-2]:
            held.append(nm)
    if not held:
        return None
    sup = float(m20[-1] if "20" in held else m30[-1])
    if c[-1] > sup * 1.12:   # بعيد عن المتوسط = فاته الدخول
        return None
    return {"ma": held, "support": sup}


def _retest(h, l, c):
    n = len(c)
    R = float(h[n - 70:n - 15].max())
    br = [k for k in range(n - 15, n - 1) if c[k] > R * 1.02]
    if not br:
        return None
    k0 = br[0]
    if c[k0:].min() < R * 0.97 or l[-3:].min() > R * 1.05 or c[-1] < R * 0.97:
        return None
    return {"R": round(R, 4), "days": int(n - 1 - k0)}


def detect(d: pd.DataFrame) -> dict | None:
    if d is None or len(d) < 130:
        return None
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n, px = len(c), float(c[-1])
    cs = pd.Series(c)
    m20, m30, m50 = (cs.rolling(k).mean().to_numpy() for k in (20, 30, 50))
    r = rsi(cs, 14).to_numpy()
    # 🚫 لا تطارد
    up5 = px / c[-6] - 1
    up10 = px / l[-10:].min() - 1
    chase = up5 > 0.25 or up10 > 0.40
    irt = _irtikaz(c, l, m20, m30, m50)
    w = WR.detect(d)
    safe = w if (w and w["status"] in ("w2", "hold5", "hold3")) else None
    ret = _retest(h, l, c)
    if not (irt or safe or ret):
        return None
    rmin = float(np.nanmin(r[-30:]))
    L = float(l[-30:].min())
    B = float(np.minimum(o[-30:], c[-30:]).min())
    body = B <= L * 1.04
    v10, v50 = float(v[-10:].mean()), float(v[-60:-10].mean())
    rng = c[-10:].max() / max(c[-10:].min(), 1e-9) - 1
    accum = v50 > 0 and v10 >= 1.5 * v50 and rng <= 0.15
    rs = None
    if "Stock Splits" in d.columns:
        s = d["Stock Splits"].fillna(0)
        x = s[(s > 0) & (s < 1)]
        if not x.empty and (d.index[-1] - x.index[-1]).days <= 365:
            rs = {"date": str(x.index[-1])[:10], "ratio": f"1:{round(1 / float(x.iloc[-1]))}"}
    zone = None
    try:
        import split_rule
        z = split_rule.split_zone(d)
        if z:
            zone = {k: z.get(k) for k in ("date", "ratio", "split_high", "half", "sweep", "status", "label", "note", "applies")}
    except Exception:
        pass
    # الدعم والخطة: الأقرب تحت السعر من (المقاومة المخترقة، قاع الدخول الآمن، المتوسط اللي ثبت فوقه)
    sups = []
    if ret:
        sups.append(("المقاومة المخترقة (صارت دعم)", ret["R"]))
    if safe:
        base = safe["w"]["L2"] if safe["status"] == "w2" else safe["sweep"]["low"]
        sups.append(("قاع W الثاني" if safe["status"] == "w2" else "قاع سحب السيولة", base))
    if irt:
        sups.append((f"متوسط {irt['ma'][0]}", irt["support"]))
    sups = [(k, s_) for k, s_ in sups if s_ and s_ <= px * 1.001]
    sup_name, sup = max(sups, key=lambda z_: z_[1]) if sups else ("قاع 30 جلسة", L)
    entry_hi = sup * 1.05
    stop = sup * (1 - STOP)
    entry = min(px, entry_hi)
    conds = {"irtikaz": bool(irt), "oversold": rmin <= 30, "body": bool(body), "safe": bool(safe), "retest": bool(ret),
             "accum": bool(accum), "split": bool(rs), "no_chase": not chase}
    pts = sum(conds[k] for k in ("irtikaz", "oversold", "body", "safe", "retest", "accum", "split"))
    return {"price": round(px, 4), "conds": conds, "points": int(pts), "chase": bool(chase),
            "up5_pct": round(up5 * 100, 1), "up10_pct": round(up10 * 100, 1),
            "rsi": round(float(r[-1]), 1), "rsi_min30": round(rmin, 1), "irt": irt, "safe": safe and {"status": safe["status"], "w": safe["w"], "sweep": safe["sweep"]},
            "retest": ret, "rs": rs, "split_zone": zone, "vol_ratio": round(v10 / v50, 2) if v50 else None, "range10_pct": round(rng * 100, 1),
            "low30": round(L, 4), "body_low30": round(B, 4),
            "ma": {"20": round(float(m20[-1]), 4), "30": round(float(m30[-1]), 4), "50": round(float(m50[-1]), 4)},
            "plan": {"support_name": sup_name, "support": round(sup, 4), "entry_lo": round(sup, 4), "entry_hi": round(entry_hi, 4),
                     "in_zone": bool(px <= entry_hi), "above_sup_pct": round((px / sup - 1) * 100, 1),
                     "stop": round(stop, 4), "stop_pct": round((1 - stop / entry) * 100, 1),
                     "t1": round(entry * (1 + T1), 4), "t2": round(entry * (1 + T2), 4)}}


def ah_plan(m: dict) -> dict:
    """قسم الأفتر من المقطع الأول: «الدعم = نص الحركة» + أول رجوع 20-30% + دخول قرب الدعم (≤5%) والهدف +15%."""
    close, hi, sup = m.get("close"), m.get("ah_high"), m.get("ah_support")
    if not (close and hi and sup):
        return {}
    half = close + (hi - close) / 2
    pull = (hi - sup) / hi * 100
    return {"half": round(half, 4), "held_half": bool(sup >= half * 0.98), "pullback_pct": round(pull, 1),
            "pull_ok": bool(15 <= pull <= 35), "entry_lo": round(sup, 4), "entry_hi": round(sup * 1.05, 4),
            "t1": round(sup * 1.05 * 1.15, 4), "stop": round(sup * 0.95, 4)}
