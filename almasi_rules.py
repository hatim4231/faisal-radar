"""
💎 كاشف «الرادار الماسي» — طريقة فيصل في سهم الارتكاز حرفياً من كتاب «طريقة فيصل» (137 صفحة، كلامه بنصه).
طلب أبوفرح (2026-12-19): «نقدر نسوي رادار ونسميه الماسي، اقرأ الملف بتركيز عالي». قراره: «كلام الكتاب» في الارتفاع السابق
(سهم الارتكاز = «سهم نازل وصل قاع وما سبق له ارتفاع قريب» — عكس شرط ≥50% برادارات فيصل الثانية).

المسار (فصل 1، الخطوات 3-7):
  ① قاع على فريم 30 يوم (أدنى سعر 30 جلسة) لسهم نازل («ابحث عن القيعان شرط عدم ارتفاع سابق»)
  ② ارتداد يختبر المقاومة («ارتداد لاختبار المقاومه بنسبه 20% غالبا» — نقبل 15%+)
  ③ يرجع للقاع: يثبت عند الدعم الثاني (فصل 12) أو يسحب السيولة تحته 5-15% ويرجع فوقه على طول (فصل 21: «غالبا 10%»)
  ④ ثبات جلستين-3 فوق الدعم بدون قاع جديد (فصل 13: «الدخول بعد ثبات الدعوم بجلستين او 3»)
  ⑤ الدخول دفعات عند الدعم بطلبات، والوقف تحت القاع («الاحمر دعم + وقف -5%»)، والأهداف رؤوس الشموع الهابطة (فصل 38).
قائمة الفحص (صفحة 133 بالكتاب): RSI ≤30 على اليومي (23-27 قبل الانفجار) · تذبذب ≤10% · فوق متوسط 30-50 · الشورت صفر/تحت 20 ألف
  · بدون قروبات · بدون طرح · بدون HRT · المقسم: 20 يوم+ على التقسيم وما صعد أول ما قسم >20% · عدد الأسهم تحت 2 مليون.
ترجمتنا للأرقام (كلامه حكم بالعين أحياناً) مكتوبة جنب كل شرط. ⚠ ما انختبر كمجموعة — قائمة مراقبة.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from faisal_rules import falling_candles, pump_candles, resistances_above, rsi

BOUNCE = 0.15        # ارتداد يختبر المقاومة (كلامه ~20%)
SWEEP_MIN, SWEEP_MAX = 0.03, 0.15   # سحب السيولة تحت القاع (كلامه 5-15%، غالباً 10%)
TEST_BAND = 0.06     # رجع «يختبر» القاع = نزل لين 6% فوقه
HOLD_MIN = 2         # ثبات جلستين-3
NEAR_SUP = 0.10      # السعر ما يبعد عن الدعم أكثر من 10% (تذبذب جاهز ≤10%)
CHASE = 0.15         # أبعد من 15% فوق الدعم = فاته الدخول («صعد فوق ماتطارده خله يولي»)
STOP_BELOW = 0.05    # الوقف −5% تحت القاع/السحب


def _prior_rise(h, l, end, look=63, window=30, pct=0.50):
    """ارتفاع ≥50% (من قاع لقمة خلال 30 جلسة) بدايته خلال آخر 3 شهور قبل القاع — «ما سبق له ارتفاع قريب»."""
    best = 0.0
    for i in range(max(0, end - look), end):
        if l[i] <= 0:
            continue
        g = h[i:min(end, i + window)].max() / l[i] - 1
        best = max(best, g)
    return best >= pct, round(best * 100)


def detect(d: pd.DataFrame, fast: bool = False) -> dict | None:
    """fast=True (للاختبار التاريخي): بدون الأهداف وشموع القروبات والتقسيم — الشروط الفنية للحالة بس."""
    if d is None or len(d) < 90:
        return None
    o = d["Open"].to_numpy(float); h = d["High"].to_numpy(float); l = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float); v = d["Volume"].to_numpy(float)
    n = len(c); px = float(c[-1])
    if px <= 0:
        return None

    # ① القاع: أدنى سعر محلي (±4 جلسات) = أدنى 30 جلسة قبله، خلال آخر 60 جلسة، وقبل آخر 3 جلسات
    best = None
    for i in range(n - 4, max(30, n - 60) - 1, -1):
        B = l[i]
        if B <= 0 or B > l[max(0, i - 30):i].min() or B > l[max(0, i - 4):i + 5].min():
            continue
        after = slice(i + 1, n)
        if i + 1 >= n:
            continue
        # ② ارتداد ≥15% بعد القاع
        hh = h[after]; jrel = int(np.argmax(hh)); j = i + 1 + jrel; neck = float(hh[jrel])
        if neck < B * (1 + BOUNCE) or j >= n - 1:
            continue
        # ③ بعد القمة: رجع يختبر القاع
        k = j + 1 + int(np.argmin(l[j + 1:])); Lr = float(l[k])
        if Lr > B * (1 + TEST_BAND) or Lr < B * (1 - SWEEP_MAX):
            continue
        best = (i, B, j, neck, k, Lr)
        break
    if not best:
        return None
    i, B, j, neck, k, Lr = best

    swept = Lr < B * (1 - SWEEP_MIN)
    sweep_pct = round((1 - Lr / B) * 100, 1) if swept else 0.0
    support = B if swept else Lr                         # بعد السحب الدعم = القاع (لازم يرجع فوقه)، وإلا = قاع الاختبار (الدعم الثاني)
    hold = n - 1 - k                                     # جلسات بعد قاع الاختبار بدون قاع أدنى (k = أدنى سعر بعد القمة)
    back_above = bool(c[-1] >= support * 0.995)
    if swept:   # «لابد اعادة السعر مباشره فوق القاع» — رجع فوقه خلال 3 جلسات
        rec = [t for t in range(k, min(n, k + 4)) if c[t] >= B]
        back_fast = bool(rec)
    else:
        back_fast = True
    closes_ok = bool((c[k + 1:] >= support * 0.99).all()) if hold > 0 else False
    above_pct = round((px / support - 1) * 100, 1)
    held = hold >= HOLD_MIN and closes_ok and back_above and back_fast

    # الهبوط قبل القاع («سهم نازل»): أعلى سعر 120 جلسة قبله ≥ القاع × 1.43 (نزل 30%+)
    hi_before = float(h[max(0, i - 120):i + 1].max())
    drop_pct = round((1 - B / hi_before) * 100)
    falling = drop_pct >= 30
    prior, prior_pct = _prior_rise(h, l, i)

    r = rsi(d["Close"]).to_numpy(float)
    rmin = float(np.nanmin(r[max(0, i - 10):])) if n else 99
    rnow = float(r[-1]) if r[-1] == r[-1] else None
    ema30 = d["Close"].ewm(span=30, adjust=False).mean().to_numpy(float)
    ema50 = d["Close"].ewm(span=50, adjust=False).mean().to_numpy(float)
    above_ma = [nm for nm, m in (("30", ema30), ("50", ema50)) if c[-1] > m[-1]]
    rng3 = float(h[-3:].max() / l[-3:].min() - 1) * 100
    pumps = 0 if fast else pump_candles(d, look=40)

    # 📊 فوليوم القاع (منطقة تجميع): متوسط فوليوم من القاع لين الآن ≥ متوسط 50 جلسة قبل القاع
    v_base = float(v[max(0, i - 50):i].mean()) if i > 5 else 0
    accum = bool(v_base and v[i:].mean() >= v_base)

    # الأهداف: رؤوس الشموع الهابطة + المقاومات فوق السعر (فصل 38: سلم أهداف، آخرها أعلى شمعة هابطة)
    res, top_fall = [], None
    if not fast:
        try:
            res = sorted([x["level"] for x in resistances_above(d, px, lookback=250)])
        except Exception:
            res = []
        try:
            fcs = [f for f in falling_candles(d, lookback=250) if f["top"] > px * 1.03]
            top_fall = max((f["top"] for f in fcs), default=None)
        except Exception:
            top_fall = None
    ladder = [x for x in res if x > px * 1.03][:5]
    if top_fall and (not ladder or top_fall > ladder[-1] * 1.02):
        ladder.append(top_fall)
    t1 = ladder[0] if ladder else None
    room = round((t1 / px - 1) * 100) if t1 else None
    t_top = ladder[-1] if ladder else None

    # التقسيم العكسي (فصل 3): مر عليه 20 يوم+، وما صعد أول ما قسم >20%
    split = None
    if not fast and "Stock Splits" in d.columns:
        s = d["Stock Splits"]
        s = s[(s > 0) & (s < 1)]
        if len(s):
            dt, val = s.index[-1], float(s.iloc[-1])
            pos = d.index.get_loc(dt)
            days = int(n - 1 - pos)
            if days <= 260:
                base = float(c[pos - 1] / val) if pos > 0 else float(o[pos])   # إغلاق ما قبل التقسيم بالسعر الجديد ≈ أول افتتاح
                first_hi = float(h[pos:min(n, pos + 3)].max())
                first_open = float(o[pos])
                rise = round((first_hi / first_open - 1) * 100) if first_open > 0 else None
                split = {"date": str(dt)[:10], "ratio": f"1:{round(1 / val)}", "days": days, "first_rise_pct": rise,
                         "zone": round(first_hi / 2, 4), "count_applies": rise is not None and rise <= 20,
                         "stage": 50 if days >= 50 else 30 if days >= 30 else 20 if days >= 20 else 0}

    # الوقف: «دخولك ع القاع مع وقف ادنى سعر» — تحت أدنى سعر (السحب) بشوي، أو −5% تحت الدعم («الاحمر دعم + وقف -5%»)
    stop = round(Lr * 0.98, 4) if swept else round(support * (1 - STOP_BELOW), 4)
    entry_hi = round(support * 1.04, 4)
    plan = {"support": round(support, 4), "bottom": round(B, 4), "sweep_low": round(Lr, 4) if swept else None, "neck": round(neck, 4),
            "batches": [round(support * 1.04, 4), round(support * 1.02, 4), round(support, 4)], "stop": stop,
            "stop_pct": round((stop / min(px, entry_hi) - 1) * 100, 1), "above_pct": above_pct,
            "ladder": [round(x, 4) for x in ladder], "t1": round(t1, 4) if t1 else None, "room_pct": room,
            "t_top": round(t_top, 4) if t_top else None, "top_pct": round((t_top / px - 1) * 100) if t_top else None}

    conds = {
        "falling": bool(falling),                              # ① نازل ووصل قاع
        "no_prior": not prior,                           # ما سبق له ارتفاع قريب
        "bounce": True,                                  # ② (شرط وجود المسار)
        "retest": True,                                  # ③
        "held": held,                                    # ④ ثبات جلستين-3
        "rsi": rmin <= 30,                               # RSI ≤30 حول القاع
        "calm": rng3 <= 10,                              # تذبذب آخر 3 جلسات ≤10%
        "ma": bool(above_ma),                            # فوق متوسط 30 أو 50
        "no_groups": pumps == 0,                         # بدون شموع قروبات
        "room": room is not None and room >= 20,         # أول هدف ≥ +20%
        "accum": accum,                                  # فوليوم القاع (تجميع)
    }
    if split:
        conds["split_ready"] = split["days"] >= 20 and (split["first_rise_pct"] is None or split["first_rise_pct"] <= 20)

    phase = "held" if held else ("swept" if swept and back_above else ("testing" if back_above else "below"))
    return {"price": round(px, 4), "phase": phase, "swept": bool(swept), "sweep_pct": sweep_pct, "hold": int(hold),
            "bottom_date": str(d.index[i])[:10], "neck_date": str(d.index[j])[:10], "test_date": str(d.index[k])[:10],
            "bounce_pct": round((neck / B - 1) * 100), "drop_pct": drop_pct, "prior_rise_pct": prior_pct, "prior": bool(prior),
            "rsi_min": round(rmin, 1), "rsi": round(rnow, 1) if rnow is not None else None, "above_ma": above_ma,
            "range3": round(rng3, 1), "pumps": int(pumps), "split": split, "conds": conds, "plan": plan,
            "chase": bool(above_pct > CHASE * 100), "near_sup": bool(above_pct <= NEAR_SUP * 100)}
