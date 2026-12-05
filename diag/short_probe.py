"""فحص: هل iborrowdesk يعطي تاريخ الشورت المتاح من IB لكل سهم (لاختبار قاعدة «كل 10 آلاف شورت = 5% هبوط»)."""
import requests, json
for s in ("OMH", "INHD", "JEM", "AAPL"):
    for u in (f"https://iborrowdesk.com/api/ticker/{s}",):
        try:
            r = requests.get(u, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            print(s, r.status_code, len(r.text), r.headers.get("content-type"))
            try:
                j = r.json()
                print("  keys", list(j)[:8])
                for k in ("daily", "real_time"):
                    if k in j and j[k]:
                        print("  ", k, len(j[k]), j[k][0], j[k][-1])
            except Exception as e:
                print("  not json", r.text[:200].replace("\n", " "))
        except Exception as e:
            print(s, "ERR", repr(e)[:150])
