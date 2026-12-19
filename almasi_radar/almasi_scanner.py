#!/usr/bin/env python3
"""
💎 الرادار الماسي — سهم الارتكاز حرفياً من كتاب «طريقة فيصل» (كلامه بنصه). طلب أبوفرح (2026-12-19). صامت (بدون تيليجرام ولا سجل).
الكاشف almasi_rules.py. الحالات:
  💎 ماسي   = المسار كامل (قاع ← ارتداد ← رجع يختبر/سحب سيولة ← ثبات جلستين+) + سهم نازل + RSI ≤30 حول القاع + بدون قروبات
              + الشورت المتاح ≤ 20 ألف («تابعه لين يبقى الشورت تحت 20 الف») + بدون طرح SEC + السعر ضمن 10% من الدعم
              + المقسم: مر 20 يوم+ وما صعد أول ما قسم >20%.
  🟡 قريب   = عند منطقة القرار (يختبر القاع / سحب السيولة / ثبت) والشورت ≤ 50 ألف — ناقصه شرط (مكتوب).
  👀 مراقبة = باقي المسارات.
ينشال: ارتفاع سابق ≥50% خلال 3 شهور قبل القاع (قرار أبوفرح «كلام الكتاب») · أبعد من 15% فوق الدعم (فاته) · الشورت فوق 50 ألف ·
HRT من الملاك («صندوق HRT اذا داخل السهم استبعده») · طرح/تخفيف متكرر.

    python almasi_radar/almasi_scanner.py --out site/almasi/index.html
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "highrisk_radar"))
import scanner as data  # noqa: E402
import almasi_rules as AM  # noqa: E402

log = data.log
OUT = ROOT / "output"
ORDER = {"diamond": 0, "near": 1, "watch": 2}
LABEL = {"diamond": "💎 ماسي", "near": "🟡 قريب", "watch": "👀 مراقبة"}
SHORT_DIAMOND, SHORT_MAX = 20_000, 50_000
MAX_SHOW = 60
PHASE = {"held": "ثبت فوق الدعم", "swept": "سحب السيولة ورجع فوق القاع", "testing": "يختبر القاع (الدعم الثاني)", "below": "تحت الدعم"}
# دراساتنا لقواعد قريبة (فرع diag-flye، مع المشطوبة، مرجع مطابق، بعد التكاليف): [القاعدة، n، فرق عن العشوائي، ± هامش، المقياس]
HIST = [["💎 الماسي نفسه (الشروط الفنية، diag/almasi_test.py)", 2320, -0.1, 0.7, "عائد خطة +20%/وقف الخطة"],
        ["💎 الماسي — وصل +100% خلال 60 جلسة", 2320, -0.3, 1.5, "نقاط نسبة"],
        ["سحب سيولة + ثبات 3 جلسات", 8088, -0.3, 0.5, "عائد خطة +20%/وقف"],
        ["القاع الثاني لـ W", 8121, -0.2, 0.5, "عائد خطة +20%/وقف"],
        ["قاع سنوي ثابت + RSI<35 (ارتكاز نايف)", 2308, -0.1, 1.9, "عائد 20 جلسة"],
        ["الدخول عند إعادة اختبار الدعم بعد الاختراق", 8190, -0.19, 0.41, "مقابل الشراء بالاختراق"]]


def chart(d):
    t = d.tail(160)
    c = t["Close"]
    r = lambda s: [round(float(x), 4) if x == x else None for x in s]  # noqa: E731
    return {"d": [str(i)[:10] for i in t.index], "o": r(t["Open"]), "h": r(t["High"]), "l": r(t["Low"]), "c": r(c),
            "ma30": r(c.ewm(span=30, adjust=False).mean()), "ma50": r(c.ewm(span=50, adjust=False).mean())}


def run(cfg) -> dict:
    t0 = time.time()
    tickers = [t for t in data.get_universe(cfg) if not (len(t) == 5 and t[-1] in "WRU") and "-" not in t]
    daily = data.download_daily(tickers, cfg)
    lo_p, hi_p = cfg["universe"].get("min_price", 0.5), cfg["universe"].get("max_price", 10)
    cand, cnt = {}, Counter()
    for t, d in daily.items():
        try:
            if float(d["Volume"].tail(20).mean()) < cfg["universe"].get("min_avg_volume", 60_000):
                continue
            if not (lo_p <= float(d["Close"].iloc[-1]) <= hi_p):
                continue
            r = AM.detect(d)
        except Exception:
            continue
        if not r:
            continue
        if r["prior"]:
            cnt["prior"] += 1
            continue
        if r["chase"]:
            cnt["chase"] += 1
            continue
        if r["phase"] == "below":
            cnt["below"] += 1
            continue
        cand[t] = r
    log(f"[الماسي] مسارات: {len(cand)} من {len(daily)} · ارتفاع سابق {cnt['prior']} · فاته {cnt['chase']} · تحت الدعم {cnt['below']}")

    rows = []
    for t, r in cand.items():
        d = daily[t]
        C = r["conds"]
        core = sum(bool(C[k]) for k in ("falling", "held", "rsi", "calm", "ma", "no_groups", "room", "accum"))
        rows.append({"symbol": t, **r, "core": core, "vol20": int(d["Volume"].tail(20).mean()), "date": str(d.index[-1])[:10],
                     "change_pct": round((float(d["Close"].iloc[-1]) / float(d["Close"].iloc[-2]) - 1) * 100, 2)})
    rows.sort(key=lambda x: (not x["conds"]["held"], -x["core"], x["plan"]["above_pct"]))
    top = rows[:160]
    infos = data.get_info([x["symbol"] for x in top], cfg) if top else {}
    try:
        ib = data.load_ib_short()
    except Exception:
        ib = {}
    for x in top:
        inf = infos.get(x["symbol"]) or {}
        sv, src = data.short_of(x["symbol"], ib, inf)
        x.update({"name": inf.get("shortName") or inf.get("longName") or x["symbol"], "country": inf.get("country"),
                  "market_cap": inf.get("marketCap"), "float": inf.get("floatShares"), "shares": inf.get("sharesOutstanding"),
                  "short": sv, "short_src": src})
    hrt_out, dil_out = [], []
    try:
        import flags
        import holders
        import sec_tools
        flags.annotate(top)
        holders.annotate(top, log)
        sec_tools.annotate(top, log)
        top, excl = sec_tools.exclude_repeat_diluters(top, log)
        dil_out = [{"symbol": e.get("symbol"), "events": e.get("events") or e.get("dates")} for e in excl]
    except Exception as e:
        log("  [الماسي] إثراء:", repr(e)[:120])
    keep = []
    for x in top:
        if x.get("hrt"):
            hrt_out.append({"symbol": x["symbol"], "period": (x["hrt"] or {}).get("period")})
            continue
        if x.get("short") is not None and x["short"] > SHORT_MAX:
            cnt["short"] += 1
            continue
        keep.append(x)
    top = keep

    for x in top:
        C, sp = x["conds"], x.get("split")
        sh = x.get("short")
        dil = (x.get("dilution") or {}).get("level") == "high"
        split_ok = C.get("split_ready", True)
        why = []
        if not C["held"]:
            why.append(f"ما ثبت جلستين فوق الدعم للحين ({PHASE[x['phase']]}، {x['hold']} جلسة)")
        if not C["falling"]:
            why.append(f"مو سهم نازل كفاية (نزل {x['drop_pct']}% بس قبل القاع)")
        if not C["rsi"]:
            why.append(f"RSI ما تشبّع (أدنى {x['rsi_min']} — فيصل: تحت 30)")
        if not C["no_groups"]:
            why.append(f"شموع قروبات {x['pumps']} («سهم عليه قروبات هج عنه»)")
        if sh is None:
            why.append("الشورت غير معروف")
        elif sh > SHORT_DIAMOND:
            why.append(f"الشورت {sh:,} (فيصل: تحت 20 ألف)")
        if dil:
            why.append("ملف طرح/تخفيف SEC خلال 30 يوم («مايكون عليه طرح»)")
        if not split_ok:
            why.append(f"تقسيم {sp['ratio']} قبل {sp['days']} يوم — " + ("صعد أول ما قسم +" + str(sp["first_rise_pct"]) + "%" if (sp.get("first_rise_pct") or 0) > 20 else "ما كمل 20 يوم"))
        if not x["near_sup"]:
            why.append(f"بعيد {x['plan']['above_pct']}% فوق الدعم (فيصل: تذبذب ≤10%)")
        if (C["held"] and C["falling"] and C["rsi"] and C["no_groups"] and sh is not None and sh <= SHORT_DIAMOND
                and not dil and split_ok and x["near_sup"]):
            st = "diamond"
        elif sh is not None and sh <= SHORT_MAX and C["falling"] and not dil and x["phase"] in ("held", "swept", "testing"):
            st = "near"
        else:
            st = "watch"
        x.update({"status": st, "label": LABEL[st], "why_not": why if st != "diamond" else [], "phase_ar": PHASE[x["phase"]]})
    try:
        import highrisk as HR
        import delist as DL
        for x in top:
            try:
                sc = HR.score(HR.features(daily[x["symbol"]]).iloc[-1])
                x["bleed"] = round(sc["pb"], 3) if sc and sc.get("pb") is not None else None
            except Exception:
                x["bleed"] = None
            try:
                x["delist"] = DL.assess(daily[x["symbol"]])
            except Exception:
                x["delist"] = None
    except Exception as e:
        log("  [الماسي] نزيف/شطب:", repr(e)[:100])
    top.sort(key=lambda x: (ORDER[x["status"]], -x["core"], x.get("bleed") if x.get("bleed") is not None else 1, x["plan"]["above_pct"]))
    total = Counter(x["status"] for x in top)
    top = top[:MAX_SHOW]
    try:
        import stock_detail
        for x in top[:40]:
            fa = stock_detail.build(x["symbol"], daily[x["symbol"]], infos.get(x["symbol"]) or {}, cfg, dilution=x.get("dilution"),
                                    flag=x.get("flag"), country_ar=x.get("country_ar"), short_available=x.get("short"))
            if fa:
                x["faisal"] = fa
    except Exception as e:
        log("  [الماسي] فيصل:", repr(e)[:100])
    for x in top:
        x["chart"] = chart(daily[x["symbol"]])
    log(f"## الرادار الماسي: 💎 {total['diamond']} · 🟡 {total['near']} · 👀 {total['watch']} · مسارات {len(rows)} · "
        f"ارتفاع سابق {cnt['prior']} · فاته {cnt['chase']} · شورت >50K {cnt['short']} · HRT {len(hrt_out)} · طرح متكرر {len(dil_out)} · {round(time.time() - t0)}ث")
    for x in top[:15]:
        p = x["plan"]
        log(f"  {x['symbol']} {x['price']} {x['label']} · {x['phase_ar']} {x['hold']}ج · دعم {p['support']} (+{p['above_pct']}%) · RSI أدنى {x['rsi_min']} · "
            f"وقف {p['stop']} · هدف1 {p['t1']} · شورت {x.get('short')} · نزيف {x.get('bleed')}")
    return {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "scanned": len(daily), "paths": len(rows),
            "excluded": {"prior": cnt["prior"], "chase": cnt["chase"], "below": cnt["below"], "short": cnt["short"],
                         "hrt": hrt_out, "dil": dil_out},
            "stocks": top, "totals": {k: total[k] for k in ORDER}, "hist": HIST, "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser(description="الرادار الماسي")
    ap.add_argument("--out", default=str(OUT / "almasi.html"))
    a = ap.parse_args()
    cfg = data.load_cfg()
    payload = run(cfg)
    if os.environ.get("GITHUB_REPOSITORY"):
        payload["actions_url"] = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/scan.yml"
    OUT.mkdir(exist_ok=True)
    (OUT / "sig_almasi.json").write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    import stock_detail
    html = stock_detail.inject((HERE / "template.html").read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")), encoding="utf-8")
    log(f"[الماسي] التقرير: {out}")


if __name__ == "__main__":
    main()
