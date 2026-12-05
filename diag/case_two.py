"""دراسة سهمين وصّى عليهم فيصل (DATA_RUN = رموز بفاصلة، افتراضي JEM,EHGO): case_jem لكل سهم + HRT + تخفيف SEC + رادار المراقبة يوم بيوم."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "diag"))
syms = [s.strip().upper() for s in (os.environ.get("DATA_RUN") or "JEM,EHGO").split(",") if s.strip()]
import case_jem as CJ, holders, sec_tools, watch_rules as WR, alpaca_data as A, scanner
for T in syms:
    print("\n" + "=" * 30, T, "=" * 30)
    CJ.T = T
    try: CJ.main()
    except Exception as e: print("خطأ case:", repr(e)[:200])
    try:
        tab = holders.hrt_table()
        inf = scanner.get_info([T], CJ.cfg).get(T) or {}
        names = [n for n in (holders.sec_title(T), inf.get("longName"), inf.get("shortName")) if n]
        print("HRT:", holders.match(T, names, tab))
    except Exception as e: print("HRT خطأ", repr(e)[:150])
    try:
        r = {"symbol": T, "name": T}
        sec_tools.annotate([r], print)
        print("SEC:", {k: r.get(k) for k in ("dilution", "dilution_forms", "dilution_note")})
        print("أحداث التخفيف:", sec_tools.dilution_events(r))
    except Exception as e: print("SEC خطأ", repr(e)[:150])
    try:
        d = A.daily([T], days=500).get(T)
        print("رادار المراقبة يوم بيوم:")
        for k in range(30, -1, -1):
            r = WR.detect(d.iloc[:len(d) - k])
            print(f"  {d.index[len(d)-k-1].date()} {d.Close.iloc[len(d)-k-1]:.3f} {r['status'] if r else '-'}")
    except Exception as e: print("مراقبة خطأ", repr(e)[:150])
