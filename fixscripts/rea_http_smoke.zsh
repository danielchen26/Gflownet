#!/bin/zsh
# rea_http_smoke.zsh <tag> [port]
# The dashboard's HTTP smoke test (scripts/server_smoke.jl) against the working tree as it is
# now: the real server file with a stand-in oracle in one process, the client in another.
# Logs: $RE/frag2/wt/smoke_<tag>_{server,client}.log and smoke_<tag>_health.json.
# Only the server process started here is stopped.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
TAG=${1:?tag}
PORT=${2:-8977}
W=$RE/frag2/wt
cd $OUT/Gflownet || exit 1
if lsof -nP -iTCP:$PORT -sTCP:LISTEN > /dev/null 2>&1; then
  echo "port $PORT is in use"; exit 1
fi
echo "START $(date '+%F %T') tag=$TAG port=$PORT"
julia --project=. scripts/server_smoke.jl serve $PORT > $W/smoke_${TAG}_server.log 2>&1 &
SPID=$!
echo $SPID > $W/smoke_${TAG}.pid
ok=0
for i in {1..150}; do
  if curl -s -m 3 "http://127.0.0.1:$PORT/api/v2/health" > /dev/null 2>&1; then ok=1; break; fi
  kill -0 $SPID 2>/dev/null || break
  sleep 2
done
if [[ $ok != 1 ]]; then
  echo "the server did not answer /api/v2/health within 300 s (server alive: $(kill -0 $SPID 2> /dev/null && echo yes || echo no))"
  tail -5 $W/smoke_${TAG}_server.log | cut -c1-200
  kill $SPID 2>/dev/null
  exit 1
fi
echo "health after $((i * 2)) s: $(curl -s -m 5 "http://127.0.0.1:$PORT/api/v2/health")"
curl -s -m 5 "http://127.0.0.1:$PORT/api/v2/health" > $W/smoke_${TAG}_health.json
julia --project=. scripts/server_smoke.jl client $PORT > $W/smoke_${TAG}_client.log 2>&1
echo "client exit=$?"
kill $SPID 2>/dev/null
sleep 2
kill -0 $SPID 2>/dev/null && kill -9 $SPID 2>/dev/null
echo "sections started: $(grep -c '^=== [0-9]' $W/smoke_${TAG}_client.log) | DONE lines: $(grep -c '^DONE' $W/smoke_${TAG}_client.log)"
echo "HTTP statuses: $(grep -o 'HTTP [0-9]*' $W/smoke_${TAG}_client.log | sort | uniq -c | tr '\n' ' ')"
echo "END $(date '+%F %T')"
