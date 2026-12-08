#!/bin/zsh
# rev2_http.zsh -- review claim: a UI choice of "100% SA" reaches the server as SA, LogP, MW one third each.
# Starts the dashboard server (scripts/server_smoke.jl serve: the real server file with a stand-in oracle)
# from the copy, starts a MULTI_OBJECTIVE_TB molecule session, posts the preference the UI would post, and
# prints what the server says it used.  Only the server started here is stopped.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
L=$OUT/fix_evidence/review2
PORT=8981
J=/Users/tianchichen/.local/bin/julia
cd $L/copy || exit 1
$J --startup-file=no --project=$L/copy scripts/server_smoke.jl serve $PORT > $L/http_server.log 2>&1 &
SPID=$!
echo "server pid $SPID started $(date '+%T')"
ok=0
for i in {1..60}; do
  if curl -s -m 2 "http://127.0.0.1:$PORT/api/v2/health" | grep -q '"status":"ok"'; then ok=1; break; fi
  sleep 3
done
echo "health after about $((i * 3)) s: ok=$ok"
if (( ok )); then
  echo "--- start a MULTI_OBJECTIVE_TB molecule session (6 episodes):"
  curl -s -m 300 -X POST "http://127.0.0.1:$PORT/api/v2/training/start" -H 'Content-Type: application/json' \
    -d '{"domain_type":"molecule","objective":"MULTI_OBJECTIVE_TB","n_episodes":6,"batch_size":8,"hidden_dim":64,"max_fragments":4}' \
    | python3 -c 'import sys,json; d=json.load(sys.stdin); print({k: d.get(k) for k in ("error","status","objective","preference_conditioned")})'
  echo "--- what the UI posts for 100% SA (PreferenceSliders.tsx lower-cases the names; the server looks up qed, sa_norm, logp_score, mw_score):"
  curl -s -m 600 -X POST "http://127.0.0.1:$PORT/api/v2/molecular/generate-pareto" -H 'Content-Type: application/json' \
    -d '{"preferences":{"qed":0,"sa":1,"logp":0,"mw":0},"n_molecules":4}' \
    | python3 -c 'import sys,json; d=json.load(sys.stdin); print("error:", d.get("error")); print("preferences_used:", d.get("preferences_used")); print("keys:", sorted(d.keys())[:12])'
fi
kill $SPID 2>/dev/null; sleep 1; kill -9 $SPID 2>/dev/null
echo "server stopped $(date '+%T'); still listening on the port: $(lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null | wc -l | tr -d ' ')"
