"""
👁 كاشف «رادار المراقبة» — «الدخول الآمن» من مقطع أبو بدر (سؤال وجواب):
  «الأحسن تدخل بعد ما يسحب السيولة ويثبت على الدعم، أو بعد نموذج W (القاع الثاني)».
نفس تعريفات الدراسة diag/abubadr_w.py بالضبط (فرع diag-flye):
  سحب سيولة: الدعم S = أدنى سعر بآخر 60 جلسة قبل يوم السحب. يوم السحب: أدنى سعر < S والإغلاق ≥ S (ذيل تحت الدعم ورجع).
             الثبات = كل الإغلاقات بعده ≥ S. نعرض السحب اللي صار خلال آخر 10 جلسات وما زال ثابت.
  W:         القاع الأول L1 = أدنى سعر بنافذة 8-60 جلسة قبل القاع الثاني (قاع محوري ±5)، قمة بينهم M ≥ +10% فوق القاعين،
             القاع الثاني L2 بين L1×0.97 و L1×1.10، وما نزل تحته 3 جلسات (هنا: 3-5 جلسات) والسعر ما زال تحت M.
  الخطة (نفس الاختبار): دخول بالسعر الحالي · هدف +20% · وقف إغلاق تحت القاع ×0.90 · أقصى 20 جلسة.
نتيجة الدراسة (2026-12-05): ولا طريقة أحسن من الدخول العشوائي بعد التكاليف (الفرق بين −0.4 و0.0 ±0.5)؛ الثبات يقلل النزيف شوي.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from faisal_rules import rsi


def _w(l, h, c):
    n = len(c)
    for j2 in range(n - 4, n - 7, -1):
        if j2 < 70 or l[j2] != l[j2 - 5:].min():
            continue
        lo, hi = j2 - 60, j2 - 8
        j1 = lo + int(np.argmin(l[lo:hi + 1]))
        L1, L2 = float(l[j1]), float(l[j2])
        if not (lo < j1 < hi and l[j1] <= l[max(0, j1 - 5):j1 + 6].min() and L1 * 0.97 <= L2 <= L1 * 1.10):
            continue
        M = float(h[j1:j2 + 1].max())
        if M >= max(L1, L2) * 1.10 and c[j2:].max() < M:
            return {"L1": round(L1, 4), "L2": round(L2, 4), "M": round(M, 4), "gap": int(j2 - j1),
                    "days": int(n - 1 - j2), "j1": int(j1 - n), "j2": int(j2 - n)}
    return None


def _sweep(l, c):
    n = len(c)
    for t in range(n - 1, max(n - 12, 61), -1):
        S = float(l[t - 60:t].min())
        if l[t] < S <= c[t]:
            held = bool(c[t + 1:].min(initial=np.inf) >= S)
            return {"support": round(S, 4), "low": round(float(l[t]), 4), "days": int(n - 1 - t), "held": held,
                    "depth": round((l[t] / S - 1) * 100, 1), "t": int(t - n)}
    return None


def detect(d: pd.DataFrame) -> dict | None:
    if d is None or len(d) < 130:
        return None
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    px = float(c[-1])
    w, sw = _w(l, h, c), _sweep(l, c)
    status = None
    if w:
        status, base = "w2", w["L2"]
    elif sw and sw["held"]:
        status = "hold5" if sw["days"] >= 5 else "hold3" if sw["days"] >= 3 else "sweep"
        base = sw["low"]
    if not status:
        return None
    stop = base * 0.90
    return {"status": status, "price": round(px, 4), "w": w, "sweep": sw if (sw and sw["held"]) else None,
            "rsi": round(float(rsi(pd.Series(c), 14).iloc[-1]), 1),
            "stop": round(stop, 4), "stop_pct": round((1 - stop / px) * 100, 1),
            "target": round(px * 1.2, 4), "above_base_pct": round((px / base - 1) * 100, 1)}
