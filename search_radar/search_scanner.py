"""
🔎 البحث في كل الرادارات — طلب أبوفرح (2026-12-23): «رادار بحث على جميع الرادارات بحيث أكتب اسم السهم ويطلع لي في أي رادار موجود وكيف وضعه».

ما يمسح شي جديد: يقرا نتائج نفس التشغيل من output/sig_*.json (كل الرادارات) + قائمة الأسبوع والسجل من trackdata/،
ويبني فهرس: لكل سهم ← بأي رادار موجود، بأي قسم (القائمة/مستبعد/مخفي)، حالته، نقاطه، سعره، وأهم سبب.
+ لأي سهم من ~5 آلاف (حتى لو مو بأي رادار): خطر النزيف 🩸 والنزول من قمة السنة وعدد الانفجارات (من output/hr_all.json لرادار عالي مخاطرة).
صامت (بدون تيليجرام ولا سجل). ليس توصية.

    python search_radar/search_scanner.py --out site/search/index.html
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "output"
TRACK = Path(os.environ.get("TRACK_DIR", ROOT / "trackdata"))

FAISAL = {"ready": "✅ مطابق", "near": "🟡 قريب", "radar": "👀 تحت الرادار", "no": "غير مطابق"}
RRN = {"ready": "🟢 جاهز", "near": "🟡 قريب", "radar": "👀 مراقبة", "watch": "👀 مراقبة"}
# (المفتاح، الاسم، الرابط، الملف، خريطة الحالات)
RADARS = [
    ("faisal_dev", "📡 فيصل المطوّر", "../", "sig_faisal_dev.json", FAISAL),
    ("faisal_orig", "📜 فيصل الأصلي", "../original/", "sig_faisal_orig.json", FAISAL),
    ("merged", "🎯 الجاهزة", "../ready/", "sig_ready.json", FAISAL),
    ("abdullah", "🌊 عبدالله", "../abdullah/", "sig_abdullah.json",
     {"ready": "🎯 متماسك", "near": "🟡 بدأ يتماسك", "radar": "👀 مراقبة", "moved": "🚀 طلع (فاته)", "invalid": "❌ كسر الدعم"}),
    ("insiders", "🟢 المطّلعين", "../insiders/", "sig_insiders.json", {"ready": "🟢 شراء داخلي قوي", "near": "🟡 شراء داخلي", "radar": "👀 مراقبة"}),
    ("accumulation", "🔍 التجميع", "../accumulation/", "sig_accumulation.json", {"ready": "🔍 تجميع مؤكد", "near": "🟡 تجميع محتمل", "radar": "👀 مراقبة"}),
    ("afterhours", "🌙 الأفتر", "../afterhours/", "sig_afterhours.json", {}),
    ("schools", "🧭 المدارس", "../schools/", "sig_schools.json",
     {"strong": "🎯 قوي", "good": "🟡 جيد", "watch": "👀 مراقبة", "ready": "🎯 قوي", "near": "🟡 جيد", "radar": "👀 مراقبة"}),
    ("runners", "🚀 الطيارات", "../runners/", "sig_runners.json", {"ready": "🚀 جاهز", "near": "🟡 قريب", "watch": "👀 مراقبة"}),
    ("highrisk", "🧨 عالي مخاطرة", "../highrisk/", "sig_highrisk.json", {}),
    ("hunt", "🏹 الصيد", "../hunt/", "sig_hunt.json", {}),
    ("revsplit", "🔄 التقسيم", "../revsplit/", "sig_revsplit.json", {}),
    ("rahib", "🔥 الرهيب", "../rahib/", "sig_rahib.json", {}),
    ("market", "🕘 الماركت", "../market/", "sig_market.json", {}),
    ("irtikaz", "⚓ الارتكاز", "../irtikaz/", "sig_irtikaz.json", {}),
    ("watch", "👁 المراقبة", "../watch/", "sig_watch.json", {}),
    ("abubadr", "🎙 أبو بدر", "../abubadr/", "sig_abubadr.json", {}),
    ("almasi", "💎 الماسي", "../almasi/", "sig_almasi.json", {}),
    ("zero", "0️⃣ المصفّر", "../zero/", "sig_zero.json", {}),
    ("delist", "⛔ الشطب", "../delisting/", "sig_delist.json", {}),
]
TRACK_NAMES = {"faisal_dev": "📡 فيصل المطوّر", "faisal_dil": "⚠ فيصل — طرح متكرر", "faisal_orig": "📜 فيصل الأصلي", "abdullah": "🌊 عبدالله",
               "insiders": "🟢 المطّلعين", "accumulation": "🔍 التجميع", "schools": "🧭 المدارس", "runners": "🚀 الطيارات",
               "highrisk": "🧨 عالي مخاطرة", "merged": "🎯 الجاهزة", "hunt": "🏹 الصيد"}
RESULT_AR = {"open": "⏳ مفتوحة", "t1": "🎯 وصل الهدف 1 (مفتوحة)", "t2": "🏆 وصل الهدف 2", "stop": "🛑 ضرب الوقف",
             "expired": "⌛ انتهت المدة", "flat": "⌛ انتهت المدة"}

GOOD = {"ready", "full", "diamond", "strong", "w2", "hold5", "held", "fire", "eligible", "steady", "runner", "pick"}
WARN = {"near", "good", "hold3", "testing", "market", "wait_pm"}
BAD = {"no", "invalid", "moved", "fail", "cancel_pm", "cancel_ah", "excluded", "out"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tone(code) -> str:
    c = str(code or "")
    if c in GOOD:
        return "g"
    if c in WARN:
        return "w"
    if c in BAD:
        return "b"
    return "i"


def short(v, n=140):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        v = " · ".join(str(x.get("text") or x.get("label") or x) if isinstance(x, dict) else str(x) for x in v[:2] if x)
    elif isinstance(v, dict):
        v = v.get("text") or v.get("label") or ""
    v = str(v).strip()
    return (v[:n] + "…") if len(v) > n else (v or None)


def num(v, nd=3):
    try:
        f = float(v)
        return round(f, nd) if f == f else None
    except Exception:
        return None


def status_of(key, r, smap):
    """(الكود، النص، النقاط) لصف من أي رادار."""
    if key in ("faisal_dev", "faisal_orig", "merged") and isinstance(r.get("irtikaz"), dict):
        I = r["irtikaz"]
        return I.get("status"), smap.get(I.get("status"), I.get("status")), num(I.get("score"), 1)
    if key == "afterhours":
        if r.get("fire"):
            return "fire", "🔥 موجة ثانية" + (" (مؤهل)" if r.get("eligible") else ""), None
        if r.get("eligible"):
            return "eligible", "✅ إشارة أفتر مؤهلة", None
        return "out", "⚪ إشارة أفتر خارج الشروط", None
    if key == "delist":
        sev = r.get("sev")
        code = {3: "no", 2: "fail", 1: "near", 0: "ready"}.get(sev, "radar")
        return code, r.get("sev_ar") or f"مستوى {sev}", None
    st = r.get("status")
    lab = r.get("label") or r.get("status_ar") or smap.get(st) or (str(st) if st else None)
    sc = r.get("score")
    if sc is None:
        sc = r.get("points", r.get("core"))
    return st, lab, num(sc, 1)


def note_of(key, r):
    if key == "afterhours":
        bits = [f"قفز {r.get('jump_pct')}% بالأفتر", f"حافظ {r.get('hold_pct')}%"]
        if r.get("limit"):
            bits.append(f"Limit {r['limit']}")
        if r.get("flags"):
            bits.append(short(r["flags"], 80))
        return " · ".join(b for b in bits if b)
    if key == "delist":
        rs = r.get("reasons") or []
        return short(" · ".join(x.get("ar", x) if isinstance(x, dict) else str(x) for x in rs) or r.get("snippet"))
    if key in ("faisal_dev", "faisal_orig", "merged"):
        I = r.get("irtikaz") or {}
        p = r.get("plan") or {}
        bits = []
        if p.get("support"):
            bits.append(f"دعم {p['support']}")
        if p.get("t1"):
            bits.append(f"هدف1 {p['t1']}")
        if p.get("stop"):
            bits.append(f"وقف {num(p['stop'])}")
        miss = [c.get("title") for c in (I.get("checks") or []) if not c.get("ok")]
        if miss:
            bits.append("ناقصه: " + "، ".join(miss[:3]))
        return " · ".join(bits) or None
    for k in ("why_not", "why", "reasons", "notes", "tags", "flags"):
        if r.get(k):
            return short(r[k])
    return None


def price_of(r):
    for k in ("price", "close", "last", "ah_last"):
        if r.get(k) is not None:
            return num(r[k], 4)
    return None


def lists_of(key, P):
    """(اسم القائمة، الصفوف، القسم بالعربي، نوع القسم) — القسم «main» = موجود بالقائمة نفسها."""
    out = []
    if key == "merged":
        out += [("steady", P.get("steady"), "🎯 أعلى 3 — الثبات", "pick"), ("runner", P.get("runner"), "🚀 أعلى 3 — الطيران", "pick"),
                ("all", P.get("all"), "مرشح بالقائمة", "main")]
    elif key == "afterhours":
        out += [("today", P.get("today"), "الليلة (مبدئي)", "main"),
                ("last_final", P.get("last_final"), f"آخر أفتر مكتمل {P.get('last_final_day') or ''}".strip(), "main")]
    else:
        out.append(("stocks", P.get("stocks"), "القائمة", "main"))
    if key in ("faisal_dev", "faisal_orig"):
        out += [("diluters", P.get("diluters"), "⚠ قسم الطرح المتكرر (مخاطرة عالية)", "warn"),
                ("hidden_radar", P.get("hidden_radar"), "👀 تحت الرادار (ملخص مخفي)", "main")]
    out += [("excluded_dilution", P.get("excluded_dilution"), "⛔ مستبعد: طرح/تخفيف متكرر", "excluded"),
            ("excluded_hrt", P.get("excluded_hrt"), "⛔ مستبعد: صندوق HRT من الملاك", "excluded"),
            ("excluded", P.get("excluded"), "⛔ مستبعد", "excluded")]
    return out


def build():
    idx: dict[str, dict] = {}
    radars = []

    def add(sym, ent, name=None, flag=None):
        sym = str(sym or "").upper().strip()
        if not sym:
            return
        e = idx.setdefault(sym, {"n": None, "f": None, "e": []})
        if name and not e["n"]:
            e["n"] = str(name)[:60]
        if flag and not e["f"]:
            e["f"] = flag
        e["e"].append(ent)

    for key, rname, url, fn, smap in RADARS:
        f = OUT / fn
        info = {"k": key, "name": rname, "url": url, "ok": False, "n": 0, "at": None}
        radars.append(info)
        if not f.exists():
            continue
        try:
            P = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            log(f"  {fn}: ما انقرا {e!r}"[:160])
            continue
        info.update(ok=True, at=P.get("generated_at"))
        if key == "highrisk":
            picks, ptxt = {str(s).upper() for s in (P.get("picks") or []) if isinstance(s, str)}, "🎯 أقوى 3 للمراقبة · "
        elif key == "runners":
            picks, ptxt = {str(s).upper() for s in ((P.get("tickets") or {}).get("symbols") or []) if isinstance(s, str)}, "🎟 تذكرة اليوم · "
        else:
            picks, ptxt = set(), ""
        seen: dict[str, dict] = {}
        for lk, rows, sec, kind in lists_of(key, P):
            if not isinstance(rows, list):
                continue
            for i, r in enumerate(rows):
                if not isinstance(r, dict):
                    continue
                sym = str(r.get("symbol") or r.get("ticker") or r.get("t") or "").upper()
                if not sym:
                    continue
                if sym in seen:            # نفس السهم بقسمين (مثل أعلى 3 + القائمة) ← سطر واحد
                    if sec not in seen[sym]["sec"]:
                        seen[sym]["sec"] += " · " + sec
                    continue
                code, lab, sc = status_of(key, r, smap)
                if kind == "excluded":
                    code = "excluded"
                    if lab is None or lab == "None":
                        lab = sec
                    else:
                        lab = f"⛔ مستبعد (كان {lab})"
                    note = short(r.get("reason") or r.get("why") or ([f"{x.get('date')} {x.get('form') or x.get('label') or ''}".strip()
                                                                       for x in (r.get("events") or []) if isinstance(x, dict)] or None)) or sec
                else:
                    note = note_of(key, r)
                if kind == "pick" and code not in BAD:
                    code = "pick"
                ent = {"k": key, "sec": sec, "c": code, "t": tone(code), "l": lab or "-", "s": sc, "p": price_of(r),
                       "r": i + 1, "of": len(rows), "x": note, "kind": kind}
                if sym in picks and kind == "main":
                    ent["sec"] = ptxt + ent["sec"]
                    ent["t"] = "g"
                if key == "highrisk" and r.get("pb") is not None:
                    ent["x"] = (f"🩸 خطر النزيف {round(float(r['pb']) * 100)}%" + (" · " + ent["x"] if ent["x"] else ""))
                if key == "zero" and r.get("sources"):
                    ent["x"] = " · ".join(f"{s.get('radar')} {s.get('status_ar')}" for s in r["sources"] if isinstance(s, dict))
                seen[sym] = ent
                add(sym, ent, r.get("name") or r.get("shortName") or r.get("company"), r.get("flag"))
        info["n"] = len(seen)

    # 📅 قائمة الأسبوع (من سجلها — الأسبوع الحالي بس)
    wk = {"k": "weekly", "name": "📅 الأسبوع", "url": "../weekly/", "ok": False, "n": 0, "at": None}
    radars.append(wk)
    try:
        W = json.loads((TRACK / "weekly_log.json").read_text(encoding="utf-8"))
        weeks = W.get("weeks") if isinstance(W, dict) else W
        cur = weeks[-1] if weeks else None
        if cur:
            wk.update(ok=True, at=cur.get("made_at"))
            picks = cur.get("picks") or []
            for i, x in enumerate(picks):
                ent = {"k": "weekly", "sec": f"قائمة أسبوع {cur.get('key')}", "c": "pick", "t": "g",
                       "l": f"📅 ضمن أعلى {len(picks)} احتمال طيران", "s": num((x.get("p") or 0) * 100, 1), "p": num(x.get("price"), 4),
                       "r": i + 1, "of": len(picks), "x": "احتمال الانفجار ×2 (خام) — تاريخياً أعلى 10 انفجر منها ~9% بالأسبوع", "kind": "main"}
                add(x.get("symbol"), ent, x.get("name"), x.get("flag"))
            wk["n"] = len(picks)
    except Exception as e:
        log("  قائمة الأسبوع:", repr(e)[:120])

    # 📈 السجل: التوصيات المفتوحة + آخر نتائج (60 يوم)
    tr = {"k": "track", "name": "📈 السجل", "url": "../track/", "ok": False, "n": 0, "at": None}
    radars.append(tr)
    try:
        T = json.loads((TRACK / "track.json").read_text(encoding="utf-8"))
        since = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
        best: dict[tuple, dict] = {}
        for t in T.get("trades", []):
            if not t.get("symbol") or (t.get("result") not in ("open", "t1") and str(t.get("date") or "") < since):
                continue
            k = (t["symbol"].upper(), t.get("radar"))
            if k not in best or str(t.get("opened_at") or t.get("date") or "") > str(best[k].get("opened_at") or best[k].get("date") or ""):
                best[k] = t
        tr.update(ok=True, n=len({k[0] for k in best}))
        for (sym, rk), t in best.items():
            res = t.get("result")
            ent = {"k": "track", "sec": TRACK_NAMES.get(rk, rk or "-"), "c": "held" if res in ("open", "t1") else ("ready" if res == "t2" else
                   ("no" if res == "stop" else "radar")), "l": RESULT_AR.get(res, res or "-"), "s": num(t.get("ret_pct"), 1),
                   "p": num(t.get("last"), 4), "r": None, "of": None, "kind": "main",
                   "x": f"توصية {t.get('date')} · دخول {t.get('entry')} · وقف {num(t.get('stop'))} · هدف1 {t.get('t1')}"
                        + (f" · الآن {t.get('ret_pct')}%" if t.get("ret_pct") is not None else "")}
            ent["t"] = "w" if res in ("open", "t1") else tone(ent["c"])
            add(sym, ent)
    except Exception as e:
        log("  السجل:", repr(e)[:120])

    # 🩸 لكل الأسهم: من حساب عالي مخاطرة (حتى اللي مو بأي رادار)
    hr = {}
    try:
        H = json.loads((OUT / "hr_all.json").read_text(encoding="utf-8"))
        for x in H.get("rows", []):
            hr[str(x["t"]).upper()] = [num(x.get("close"), 4), num(x.get("pb"), 3), num(x.get("dd252"), 3),
                                       int(x["n_ep252"]) if x.get("n_ep252") is not None else None, num(x.get("dv20"), 0),
                                       (x.get("name") or "")[:50] or None]
        hr_date = H.get("sig_date")
    except Exception as e:
        hr_date = None
        log("  hr_all:", repr(e)[:120])

    order = {"g": 0, "w": 1, "i": 2, "b": 3}
    for v in idx.values():
        v["e"].sort(key=lambda e: (e["k"] == "track", e["kind"] == "excluded", order.get(e["t"], 2)))
    return {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "radars": radars, "idx": idx, "hr": hr, "hr_date": hr_date}


def main():
    ap = argparse.ArgumentParser(description="البحث في كل الرادارات")
    ap.add_argument("--out", default=str(OUT / "search.html"))
    a = ap.parse_args()
    t0 = time.time()
    payload = build()
    if os.environ.get("GITHUB_REPOSITORY"):
        payload["actions_url"] = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/scan.yml"
    ok = [r["name"] for r in payload["radars"] if r["ok"]]
    miss = [r["name"] for r in payload["radars"] if not r["ok"]]
    log(f"[البحث] {len(payload['idx'])} سهم بالرادارات · {len(payload['hr'])} سهم بحساب النزيف · رادارات مقروءة {len(ok)}"
        + (f" · ناقص: {', '.join(miss)}" if miss else "") + f" · {round(time.time() - t0, 1)}ث")
    multi = sorted(((s, len({e['k'] for e in v['e'] if e['kind'] != 'excluded' and e['k'] != 'track'})) for s, v in payload["idx"].items()),
                   key=lambda x: -x[1])[:10]
    log("  أكثر الأسهم ظهوراً:", ", ".join(f"{s}({n})" for s, n in multi))
    html = (HERE / "template.html").read_text(encoding="utf-8")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":")).replace("</", "<\\/")),
                   encoding="utf-8")
    log(f"[البحث] الصفحة: {out}")


if __name__ == "__main__":
    main()
