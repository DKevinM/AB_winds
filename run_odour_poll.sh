#!/bin/bash
set -e

cd /opt/airquality/github/AB_winds
source /opt/airquality/venv/bin/activate
set -a
source /opt/airquality/config/intelligence.env
set +a

LOCKFILE="/opt/airquality/locks/ab_winds_git.lock"
mkdir -p "$(dirname "$LOCKFILE")"

# One run at a time: cron fires every 5 min and a 50,000-particle run can take longer (2026-12-08).
exec 201>/opt/airquality/locks/ab_winds_odour_run.lock
if ! flock -n 201; then
  echo "Odour run still in progress - skipping."
  exit 0
fi

(
  flock -w 120 200
  git fetch origin
  git pull --rebase origin main
) 200>"$LOCKFILE"

if [ ! -f trigger_request.json ]; then
  echo "No trigger_request.json - nothing to do."
  exit 0
fi

STATUS=$(python3 -c "import json; print(json.load(open('trigger_request.json')).get('status',''))")

if [ "$STATUS" != "pending" ]; then
  echo "trigger_request.json status is '$STATUS' - nothing to do."
  exit 0
fi

echo "Pending request found - running odour back trajectory model."

export LAT=$(python3 -c "import json; print(json.load(open('trigger_request.json'))['lat'])")
export LON=$(python3 -c "import json; print(json.load(open('trigger_request.json'))['lon'])")
export TIME_LOCAL=$(python3 -c "import json; print(json.load(open('trigger_request.json'))['time_local'])")
export HOURS=$(python3 -c "import json; print(json.load(open('trigger_request.json'))['hours'])")

# 2026-10-13: physics-based LS + Gaussian puff model (odour/run_dispersion.py)
# replaces odour/backtraj_core.py - same inputs and the same three map files,
# plus footprint maps. Roll back by pointing this line at backtraj_core.py.
# 50,000 particles for this page (Kevin, 2026-12-08): N_PARTICLES is per start height, x 3 heights (10/40/80 m).
export N_PARTICLES=16667
REQ_ID=$(python3 -c "import json; print(json.load(open('trigger_request.json')).get('request_id',''))")
export DIRECTION=$(python3 -c "import json; print('forward' if json.load(open('trigger_request.json')).get('direction') == 'forward' else 'backward')")
# The whole run must sit inside the winds we have (past the last forecast hour the model would silently reuse the
# last wind). RUN_ERROR is shown on the page.
RUN_ERROR=$(python3 odour/check_window.py) || true
if [ -z "$RUN_ERROR" ] && nice -n 10 python3 odour/run_dispersion.py; then
  python3 - <<'PYEOF'
import json, datetime
req = json.load(open("trigger_request.json"))
req["status"] = "completed"
req["completed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(req, open("trigger_request.json", "w"), indent=2)
PYEOF
  echo "Model run complete."
else
  RUN_ERROR="$RUN_ERROR" python3 - <<'PYEOF'
import json, datetime, os
req = json.load(open("trigger_request.json"))
req["status"] = "failed"
req["error"] = os.environ.get("RUN_ERROR") or "The model run failed on the server."
req["failed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(req, open("trigger_request.json", "w"), indent=2)
PYEOF
  echo "Model run FAILED."
fi

(
  flock -w 120 200

  # If someone asked for another run while this one was going, keep their pending request (the next cron
  # tick runs it) instead of overwriting it, which would also conflict on the rebase below.
  git fetch origin
  NEW_ID=$(git show origin/main:trigger_request.json | python3 -c "import json,sys; print(json.load(sys.stdin).get('request_id',''))" || true)
  if [ -n "$NEW_ID" ] && [ "$NEW_ID" != "$REQ_ID" ]; then
    echo "Newer request $NEW_ID is waiting - leaving it pending."
    git checkout -- trigger_request.json
  fi
  git add odour_data/*.geojson trigger_request.json
  # Conditional: a run that fails before this write step (or an older run)
  # won't have the file, and set -e would otherwise abort this whole block
  # (including the trigger_request.json status push) on git add's missing-
  # pathspec error.
  if [ -f odour_data/backtraj_windseries.json ]; then
    git add odour_data/backtraj_windseries.json
  fi
  for f in odour_data/source_ranking.json odour_data/model_info.json; do
    if [ -f "$f" ]; then git add "$f"; fi
  done

  if git diff --cached --quiet; then
      echo "No changes to commit."
      exit 0
  fi

  git commit -m "Odour trajectory run: $(python3 -c "import json; print(json.load(open('trigger_request.json'))['status'])")"
  for attempt in 1 2 3; do
      if git push origin main; then
          break
      fi
      echo "push rejected (attempt $attempt/3); rebasing onto latest and retrying..."
      git pull --rebase origin main
  done
) 200>"$LOCKFILE"
