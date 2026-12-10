#!/usr/bin/env python3
"""
🎙 رادار أبو بدر — يطبق توصيات المقاطع الثلاثة (دردشة عامة · استكمال · سؤال وجواب). طلب أبوفرح (2026-12-10). صامت (بدون تيليجرام ولا سجل).
الكاشف abubadr_rules.py. الحالات:
  🎯 مكتمل  = دخول (ارتكازه / دخول آمن / اختبار مقاومة مخترقة) + قاع بجسم شمعة + 4 شروط أو أكثر + الشورت ≤ 50 ألف + HRT مو من الملاك + بدون طرح SEC
  🟡 قريب   = دخول + 3 شروط أو أكثر + الشورت معروف ≤ 50 ألف (أبوفرح: «ضيقها بشرط الشورت»)
  👀 مراقبة = دخول بس
  اللي «يطارد» (طار +25% بـ 5 جلسات أو +40% من قاع 10) ينشال — «لا تطارد سهم طاير».
قسم الأفتر/البري: يقرا output/sig_market.json (رادار الماركت بنفس التشغيل) ويطبق «الدعم = نص الحركة» وخطة +15%.

    python abubadr_radar/abubadr_scanner.py --out site/abubadr/index.html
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
import abubadr_rules as AB  # noqa: E402

log = data.log
OUT = ROOT / "output"
ORDER = {"full": 0, "near": 1, "watch": 2}
LABEL = {"full": "🎯 مكتمل", "near": "🟡 قريب", "watch": "👀 مراقبة"}
MAX_SHORT = 50_000
MAX_SHOW = 60
# دراساتنا لقواعده (فرع diag-flye، 2023-12 → 2026-12، ~2,700 سهم مع المشطوبة، مرجع مطابق، بعد التكاليف):
# [القاعدة، n، فرق الخطة عن العشوائي، ± هامش]
HIST = [["سحب سيولة + ثبات 5 جلسات", 7436, -0.0, 0.5],
        ["القاع الثاني لـ W", 8121, -0.2, 0.5],
        ["الدخول عند إعادة اختبار المقاومة المخترقة (مقابل الشراء بالاختراق)", 8190, -0.19, 0.41],
        ["قاع بجسم شمعة (مقابل قاع بذيل)", 10000, 0.34, 0.76],
        ["سهم الماركت (APUS) — صفقة الخطة صافي %", 141, -2.3, 2.9]]


def chart(d):
    t = d.tail(160)
    c = t["Close"]
    r = lambda s: [round(float(x), 4) if x == x else None for x in s]  # noqa: E731
    return {"d": [str(i)[:10] for i in t.index], "o": r(t["Open"]), "h": r(t["High"]), "l": r(t["Low"]), "c": r(c),
            "ma20": r(c.rolling(20).mean()), "ma30": r(c.rolling(30).mean()), "ma50": r(c.rolling(50).mean())}


def intraday():
    """قسم الأفتر/البري من رادار الماركت (نفس التشغيل)."""
    try:
        m = json.loads((OUT / "sig_market.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    rows = []
    for s in m.get("stocks") or []:
        p = AB.ah_plan(s)
        if not p:
            continue
        rows.append({"symbol": s.get("symbol"), "name": s.get("name"), "flag": s.get("flag"), "status": s.get("status"), "label": s.get("label"),
                     "close": s.get("close"), "ah_high": s.get("ah_high"), "ah_support": s.get("ah_support"), "jump_pct": s.get("jump_pct"),
                     "pm_support": s.get("pm_support"), "short": s.get("short"), "why": s.get("why"), "warn": s.get("warn"), **p})
    return {"D": m.get("D"), "N": m.get("N"), "ny_time": m.get("ny_time"), "stocks": rows}


def run(cfg) -> dict:
    t0 = time.time()
    tickers = [t for t in data.get_universe(cfg) if not (len(t) == 5 and t[-1] in "WRU") and "-" not in t]
    daily = data.download_daily(tickers, cfg)
    lo_p, hi_p = cfg["universe"].get("min_price", 0.5), cfg["universe"].get("max_price", 10)
    cand, chase = {}, 0
    for t, d in daily.items():
        try:
            if float(d["Volume"].tail(20).mean()) < cfg["universe"].get("min_avg_volume", 60_000):
                continue
            if not (lo_p <= float(d["Close"].iloc[-1]) <= hi_p):
                continue
            r = AB.detect(d)
        except Exception:
            continue
        if not r:
            continue
        if r["chase"]:
            chase += 1
            continue
        cand[t] = r
    log(f"[أبو بدر] مرشحين: {len(cand)} من {len(daily)} · انشال لأنه يطارد: {chase}")
    rows = []
    for t, r in cand.items():
        d = daily[t]
        rows.append({"symbol": t, **r, "change_pct": round((float(d["Close"].iloc[-1]) / float(d["Close"].iloc[-2]) - 1) * 100, 2),
                     "vol20": int(d["Volume"].tail(20).mean()), "date": str(d.index[-1])[:10]})
    rows.sort(key=lambda x: (-x["points"], -x["conds"]["body"], x["plan"]["above_sup_pct"]))
    top = rows[:150]
    infos = data.get_info([x["symbol"] for x in top], cfg) if top else {}
    try:
        ib = data.load_ib_short()
    except Exception:
        ib = {}
    for x in top:
        inf = infos.get(x["symbol"]) or {}
        sv, src = data.short_of(x["symbol"], ib, inf)
        x.update({"name": inf.get("shortName") or inf.get("longName") or x["symbol"], "country": inf.get("country"),
                  "market_cap": inf.get("marketCap"), "float": inf.get("floatShares"), "short": sv, "short_src": src, "flags": []})
    try:
        import flags
        import holders
        import sec_tools
        flags.annotate(top)
        holders.annotate(top, log)
        sec_tools.annotate(top, log)
    except Exception as e:
        log("  [أبو بدر] إثراء:", repr(e)[:100])
    for x in top:
        C = x["conds"]
        entry = C["irtikaz"] or C["safe"] or C["retest"]
        short_ok = x.get("short") is not None and x["short"] <= MAX_SHORT
        dil = (x.get("dilution") or {}).get("level") == "high"
        why = []
        if not short_ok:
            why.append("الشورت " + (f"{x['short']:,}" if x.get("short") is not None else "غير معروف") + " (حده 50 ألف)")
        if x.get("hrt"):
            why.append("صندوق HRT من الملاك («ما يطلع»)")
        if dil:
            why.append("ملف طرح/تخفيف SEC خلال 30 يوم")
        if not C["body"]:
            why.append("القاع ذيل بس — ما فيه قاع بجسم شمعة")
        if entry and C["body"] and x["points"] >= 4 and short_ok and not x.get("hrt") and not dil:
            st = "full"
        elif entry and x["points"] >= 3 and short_ok:   # أبوفرح 2026-12-10: «ضيقها بشرط الشورت»
            st = "near"
        else:
            st = "watch"
        x.update({"status": st, "label": LABEL[st], "why_not": why if st != "full" else [], "short_zero": x.get("short") == 0})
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
        log("  [أبو بدر] نزيف/شطب:", repr(e)[:100])
    top.sort(key=lambda x: (ORDER[x["status"]], -x["points"], x.get("bleed") if x.get("bleed") is not None else 1, x["plan"]["above_sup_pct"]))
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
        log("  [أبو بدر] فيصل:", repr(e)[:100])
    for x in top:
        x["chart"] = chart(daily[x["symbol"]])
    ih = intraday()
    log(f"## رادار أبو بدر: 🎯 {total['full']} · 🟡 {total['near']} · 👀 {total['watch']} (من أعلى {min(150, len(rows))}) · كل المرشحين {len(rows)} · "
        f"يطارد {chase} · الأفتر {len((ih or {}).get('stocks') or [])} · {round(time.time() - t0)}ث")
    for x in top[:15]:
        p = x["plan"]
        log(f"  {x['symbol']} {x['price']} {x['label']} · نقاط {x['points']} · {p['support_name']} {p['support']} (+{p['above_sup_pct']}%) · وقف {p['stop']} · شورت {x.get('short')} · نزيف {x.get('bleed')}")
    return {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "scanned": len(daily), "candidates": len(rows), "chase": chase,
            "stocks": top, "totals": {k: total[k] for k in ORDER}, "hist": HIST, "intraday": ih, "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser(description="رادار أبو بدر")
    ap.add_argument("--out", default=str(OUT / "abubadr.html"))
    a = ap.parse_args()
    cfg = data.load_cfg()
    payload = run(cfg)
    if os.environ.get("GITHUB_REPOSITORY"):
        payload["actions_url"] = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/scan.yml"
    OUT.mkdir(exist_ok=True)
    (OUT / "sig_abubadr.json").write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    import stock_detail
    html = stock_detail.inject((HERE / "template.html").read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")), encoding="utf-8")
    log(f"[أبو بدر] التقرير: {out}")


if __name__ == "__main__":
    main()
