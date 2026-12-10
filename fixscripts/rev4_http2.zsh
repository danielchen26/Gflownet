#!/bin/zsh
# rev4_http2.zsh (a copy of rev2_http2.zsh run on another tree) -- what the two molecular routes return for three different preferences:
# the dashboard's own key names (qed, sa, logp, mw) and the server's key names (qed, sa_norm,
# logp_score, mw_score).  Server started from the copy with scripts/server_smoke.jl serve (stand-in
# oracle); only that server is stopped.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
L=$OUT/fix_evidence/review4
T=${REV4_TREE:?set REV4_TREE to the tree to serve}
PORT=${REV4_PORT:-8984}
J=/Users/tianchichen/.local/bin/julia
cd $T || exit 1
$J --startup-file=no --project=$T scripts/server_smoke.jl serve $PORT > $L/${REV4_TAG:-http2}_server.log 2>&1 &
SPID=$!
echo "server pid $SPID started $(date '+%F %T')"
ok=0
for i in {1..60}; do
  if curl -s -m 2 "http://127.0.0.1:$PORT/api/v2/health" | grep -q '"status":"ok"'; then ok=1; break; fi
  sleep 3
done
echo "health after about $((i * 3)) s: ok=$ok"
if (( ok )); then
  curl -s -m 300 -X POST "http://127.0.0.1:$PORT/api/v2/training/start" -H 'Content-Type: application/json' \
    -d '{"domain_type":"molecule","objective":"MULTI_OBJECTIVE_TB","n_episodes":6,"batch_size":8,"hidden_dim":64,"max_fragments":4}' \
    | python3 -c 'import sys,json; d=json.load(sys.stdin); print("session:", {k: d.get(k) for k in ("error","status","objective")})'
  post() {  # $1 label, $2 json body
    echo "--- generate-pareto, $1"
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/api/v2/molecular/generate-pareto" -H 'Content-Type: application/json' -d "$2" \
      | python3 -c '
import sys, json
d = json.load(sys.stdin)
print("  error:", d.get("error"), "| preferences_used:", {k: round(v, 4) for k, v in (d.get("preferences_used") or {}).items()})
print("  molecules:", len(d.get("molecules") or []), "| pareto_front:", len(d.get("pareto_front") or []), "| hypervolume:", d.get("hypervolume"))
for m in (d.get("molecules") or [])[:3]:
    print("   ", m.get("smiles"), {k: round(v, 4) for k, v in m["objectives"].items()}, "pareto:", m.get("is_pareto_optimal"))'
  }
  post "dashboard keys, 100% SA" '{"preferences":{"qed":0,"sa":1,"logp":0,"mw":0},"n_molecules":8}'
  post "dashboard keys, 100% QED" '{"preferences":{"qed":1,"sa":0,"logp":0,"mw":0},"n_molecules":8}'
  post "server keys, 100% SA (sa_norm)" '{"preferences":{"qed":0,"sa_norm":1,"logp_score":0,"mw_score":0},"n_molecules":8}'
  echo "--- GET /api/v2/molecular/pareto-front"
  curl -s -m 300 "http://127.0.0.1:$PORT/api/v2/molecular/pareto-front" | python3 -c '
import sys, json
d = json.load(sys.stdin)
print("  keys:", sorted(d.keys()))
print("  points:", len(d.get("points") or []), "| hypervolume:", d.get("hypervolume"), "| objective_names:", d.get("objective_names"))
for p in (d.get("points") or [])[:3]:
    print("   ", p.get("smiles"), {k: round(v, 4) for k, v in p["objectives"].items()}, "pareto:", p.get("is_pareto_optimal"))'
fi
kill $SPID 2>/dev/null; sleep 1; kill -9 $SPID 2>/dev/null
echo "server stopped $(date '+%T'); still listening on the port: $(lsof -nP -iTCP:$PORT -sTCP:LISTEN 2>/dev/null | wc -l | tr -d ' ')"
