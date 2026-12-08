# Start the package's web backend on a local port with a temporary database, so that
# its routes can be queried without writing anything into the repository.
#
#   julia --project=<clone> fix_server_smoke.jl <clone> <port> <db path>

const CLONE = abspath(ARGS[1])
const PORT = parse(Int, ARGS[2])
const DB = abspath(ARGS[3])

push!(LOAD_PATH, joinpath(CLONE, "src"))
include(joinpath(CLONE, "src", "utils", "visualization", "api", "unified_server.jl"))

@info "smoke check: starting server" port=PORT db=DB
start_real_training_server(port=PORT, host="127.0.0.1", db_path=DB)
