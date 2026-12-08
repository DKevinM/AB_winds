"""Is the requested run (TIME_LOCAL, HOURS, DIRECTION) inside the HRDPS winds we have? Prints a plain message if
not, nothing if it is fine. Used by run_odour_poll.sh; same rule as server/main.py /ls-run. 2026-12-08"""
import datetime as dt
import glob
import os
import re
import sys
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py"))
TZ = ZoneInfo("America/Edmonton")


def main():
    start = dt.datetime.fromisoformat(os.environ["TIME_LOCAL"]).replace(tzinfo=TZ)
    span = dt.timedelta(hours=float(os.environ["HOURS"]))
    lo, hi = (start, start + span) if os.environ.get("DIRECTION") == "forward" else (start - span, start)
    times = []
    for p in glob.glob(os.path.join(ROOT, "met_data", "ab_met_*.json.gz")):
        m = re.search(r"ab_met_(\d{8})_(\d{2})Z_f(\d{3})", p)
        if m:
            run = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
            times.append(run + dt.timedelta(hours=int(m.group(3))))
    last = max(times) if times else None
    try:
        import wind_archive
        archived = wind_archive.archived_first_valid()
        if archived:
            times.append(archived)
    except Exception:
        pass
    if not times:
        return "No wind data on the server."
    f = lambda t: t.astimezone(TZ).strftime("%b %-d, %-I %p")
    if lo < min(times):
        return f"Wind data only goes back to {f(min(times))}. Pick a later time or fewer hours."
    if last and hi > last:
        return f"The wind forecast only reaches {f(last)}. Pick an earlier time or fewer hours."
    return ""


if __name__ == "__main__":
    try:
        msg = main()
    except Exception as exc:
        msg = f"The time or hours could not be read ({type(exc).__name__})."
    if msg:
        print(msg)
