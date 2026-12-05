#!/usr/bin/env python3
"""
👁 رادار المراقبة — «الدخول الآمن» من مقطع أبو بدر. طلب أبوفرح (2026-12-05): «ابنه وسمه رادار مراقبة» بعد الدراسة. صامت (بدون تيليجرام ولا سجل).
الكاشف watch_rules.py. الحالات:
  🟢 W قاع ثاني      = نموذج W، القاع الثاني ثبت 3-5 جلسات والسعر تحت القمة الوسطى
  ✅ ثبت 5+ جلسات    = سحب سيولة تحت دعم 60 جلسة ورجع، وكل الإغلاقات بعده فوق الدعم 5-10 جلسات
  🟡 ثبت 3-4 جلسات
  👀 سحب جديد        = سحب سيولة خلال آخر 0-2 جلسة وما زال فوق الدعم
كل بطاقة فيها 🩸 خطر النزيف + خطر الشطب + SEC + تحليل فيصل. نفس المجال العام (0.5-10$، فوليوم 20 ≥ 60K) — الشورت/HRT معلومة بس.

    python watch_radar/watch_scanner.py --out site/watch/index.html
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
import watch_rules as WR  # noqa: E402

log = data.log
OUT = ROOT / "output"
ORDER = {"w2": 0, "hold5": 1, "hold3": 2, "sweep": 3}
LABEL = {"w2": "🟢 W قاع ثاني", "hold5": "✅ سحب سيولة + ثبت 5+", "hold3": "🟡 سحب سيولة + ثبت 3", "sweep": "👀 سحب سيولة جديد"}
# نتيجة الدراسة diag/abubadr_w.py (2026-12-05، 2,721 سهم مع المشطوبة، 2023-12 → 2026-12، مرجع مطابق، بعد التكاليف):
# n · فرق خطة (+20%/وقف القاع −10%، 20 جلسة) عن العشوائي ± هامش · فرق النزيف (يلمس −30%)
HIST = [["سحب سيولة — دخول فوري", 9495, -0.4, 0.5, 2.9],
        ["سحب سيولة + ثبات 3 جلسات", 8088, -0.3, 0.5, 2.0],
        ["سحب سيولة + ثبات 5 جلسات", 7436, -0.0, 0.5, 1.6],
        ["W — دخول عند القاع الثاني", 8121, -0.2, 0.5, -0.8],
        ["W — بعد اختراق القمة الوسطى (كلاسيكي)", 2822, -1.0, 0.9, 3.2]]
MAX_SHOW = 60


def chart(d):
    t = d.tail(120)
    c = t["Close"]
    return {"d": [str(i)[:10] for i in t.index], "o": [round(float(x), 4) for x in t["Open"]], "h": [round(float(x), 4) for x in t["High"]],
            "l": [round(float(x), 4) for x in t["Low"]], "c": [round(float(x), 4) for x in c],
            "ma20": [round(float(x), 4) if x == x else None for x in c.rolling(20).mean()]}


def run(cfg) -> dict:
    t0 = time.time()
    tickers = [t for t in data.get_universe(cfg) if not (len(t) == 5 and t[-1] in "WRU") and "-" not in t]
    daily = data.download_daily(tickers, cfg)
    lo_p, hi_p = cfg["universe"].get("min_price", 0.5), cfg["universe"].get("max_price", 10)
    cand = {}
    for t, d in daily.items():
        try:
            if float(d["Volume"].tail(20).mean()) < cfg["universe"].get("min_avg_volume", 60_000):
                continue
            if not (lo_p <= float(d["Close"].iloc[-1]) <= hi_p):
                continue
            r = WR.detect(d)
        except Exception:
            continue
        if r:
            cand[t] = r
    log(f"[المراقبة] مرشحين: {len(cand)} من {len(daily)} · " + " · ".join(f"{LABEL[k]} {v}" for k, v in Counter(r['status'] for r in cand.values()).items()))
    rows = []
    for t, r in cand.items():
        d = daily[t]
        rows.append({"symbol": t, "label": LABEL[r["status"]], **r,
                     "change_pct": round((float(d["Close"].iloc[-1]) / float(d["Close"].iloc[-2]) - 1) * 100, 2),
                     "vol20": int(d["Volume"].tail(20).mean()), "date": str(d.index[-1])[:10], "chart": chart(d)})
    try:
        import highrisk as HR
        import delist as DL
        for x in rows:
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
        log("  [المراقبة] نزيف/شطب:", repr(e)[:100])
    # الترتيب: الحالة ثم الأقل نزيفاً ثم الأقرب للقاع
    rows.sort(key=lambda x: (ORDER[x["status"]], x.get("bleed") if x.get("bleed") is not None else 1, x["above_base_pct"]))
    total = Counter(x["status"] for x in rows)
    rows = rows[:MAX_SHOW]
    infos = data.get_info([x["symbol"] for x in rows], cfg) if rows else {}
    try:
        ib = data.load_ib_short()
    except Exception:
        ib = {}
    for x in rows:
        inf = infos.get(x["symbol"]) or {}
        sv, src = data.short_of(x["symbol"], ib, inf)
        x.update({"name": inf.get("shortName") or inf.get("longName") or x["symbol"], "country": inf.get("country"),
                  "market_cap": inf.get("marketCap"), "float": inf.get("floatShares"), "short": sv, "short_src": src, "flags": []})
    try:
        import flags
        import sec_tools
        flags.annotate(rows)
        sec_tools.annotate(rows, log)
    except Exception as e:
        log("  [المراقبة] إثراء:", repr(e)[:100])
    try:
        import stock_detail
        for x in rows[:40]:
            fa = stock_detail.build(x["symbol"], daily[x["symbol"]], infos.get(x["symbol"]) or {}, cfg, dilution=x.get("dilution"),
                                    flag=x.get("flag"), country_ar=x.get("country_ar"), short_available=x.get("short"))
            if fa:
                x["faisal"] = fa
    except Exception as e:
        log("  [المراقبة] فيصل:", repr(e)[:100])
    log(f"## رادار المراقبة: " + " · ".join(f"{LABEL[k]} {total[k]}" for k in ORDER) + f" · معروض {len(rows)} · {round(time.time() - t0)}ث")
    for x in rows[:15]:
        log(f"  {x['symbol']} {x['price']} {x['label']} · فوق القاع {x['above_base_pct']}% · وقف {x['stop']} (−{x['stop_pct']}%) · نزيف {x.get('bleed')} · شورت {x.get('short')}")
    return {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "scanned": len(daily), "stocks": rows,
            "totals": {k: total[k] for k in ORDER}, "hist": HIST, "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser(description="رادار المراقبة")
    ap.add_argument("--out", default=str(OUT / "watch.html"))
    a = ap.parse_args()
    cfg = data.load_cfg()
    payload = run(cfg)
    if os.environ.get("GITHUB_REPOSITORY"):
        payload["actions_url"] = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/scan.yml"
    OUT.mkdir(exist_ok=True)
    (OUT / "sig_watch.json").write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    import stock_detail
    html = stock_detail.inject((HERE / "template.html").read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")), encoding="utf-8")
    log(f"[المراقبة] التقرير: {out}")


if __name__ == "__main__":
    main()
