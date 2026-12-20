"""NUWE: تداولات الأسبوع الماضي (يومي + ساعة فيها البري/الأفتر) + أخبار Alpaca + ملفات SEC الأخيرة + تشخيص كل الرادارات (full_case)."""
import os, sys, json, runpy
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import requests
import alpaca_data as A
import sec_tools

T = (os.environ.get("DATA_RUN") or "NUWE").strip().upper()
d = A.daily([T], days=400).get(T)
print("== يومي آخر 45 جلسة")
for ix, r in d.tail(45).iterrows():
    print(f"  {ix.date()}  O {r.Open:.3f} H {r.High:.3f} L {r.Low:.3f} C {r.Close:.3f} V {r.Volume:,.0f} split={r['Stock Splits']}")
print("  52w high/low:", round(d.High.tail(252).max(), 3), round(d.Low.tail(252).min(), 3))
hb = A.bars([T], "1Hour", datetime(2026, 12, 8, tzinfo=timezone.utc)).get(T)
if hb is not None:
    ses = A.session_of(hb.index)
    print("\n== شموع الساعة من 8 ديسمبر (نيويورك)")
    for ix, r in hb.iterrows():
        print(f"  {ix.strftime('%m-%d %H:%M')} {ses.loc[ix]:>3}  {r.Open:.3f}/{r.High:.3f}/{r.Low:.3f}/{r.Close:.3f}  {r.Volume:,.0f}")
try:
    j = requests.get("https://data.alpaca.markets/v1beta1/news", headers=A._headers(),
                     params={"symbols": T, "limit": 50, "start": "2026-10-01T00:00:00Z"}, timeout=30).json()
    print("\n== أخبار Alpaca")
    for n in j.get("news", []):
        print(f"  {n['created_at'][:16]}  {n['headline']}\n      {(n.get('summary') or '')[:400]}")
except Exception as e:
    print("news err", e)
try:
    cik = sec_tools._cik(T)
    sub = sec_tools._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    r = sub["filings"]["recent"]
    print("\n== ملفات SEC الأخيرة")
    for i in range(min(40, len(r["form"]))):
        if r["filingDate"][i] < "2026-09-01": break
        print(f"  {r['filingDate'][i]} {r['form'][i]:<10} {r['primaryDocDescription'][i]} {r['items'][i]}")
except Exception as e:
    print("sec err", e)
sys.argv = ["full_case.py", T]
runpy.run_path(str(ROOT / "diag" / "full_case.py"), run_name="__main__")
