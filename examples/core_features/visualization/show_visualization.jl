# Run from any directory: julia examples/core_features/visualization/show_visualization.jl
using Pkg
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
Pkg.activate(REPO_ROOT)
using HTTP
using Sockets

const WEB_DIR = joinpath(REPO_ROOT, "src", "utils", "visualization", "web")

function require_available_port(port)
    # Report a conflicting service without interfering with it.
    listener = try
        listen(ip"127.0.0.1", port)
    catch err
        error("Cannot start the dashboard on port $port: ", sprint(showerror, err))
    end
    close(listener)
end

function wait_ready(child, url, timeout)
    deadline = time() + timeout
    while time() < deadline
        process_running(child) || error("Service exited while starting $url (exit $(child.exitcode))")
        response = try
            HTTP.get(url; status_exception=false, connect_timeout=1, readtimeout=2, retry=false)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        !isnothing(response) && response.status == 200 && return
        sleep(0.25)
    end
    error("Timed out waiting for $url")
end

function stop_child(child)
    isnothing(child) && return
    if process_running(child)
        kill(child)
        timedwait(() -> !process_running(child), 5) == :timed_out && kill(child, Base.SIGKILL)
    end
    wait(child)
end

function main()
    require_available_port(8080)
    require_available_port(5173)
    vite = joinpath(WEB_DIR, "node_modules", "vite", "bin", "vite.js")
    if !isfile(vite)
        run(Cmd(`npm ci`; dir=WEB_DIR))
    end

    api = nothing
    web = nothing
    try
        api_cmd = addenv(`$(Base.julia_cmd()) --project=$REPO_ROOT $(joinpath(REPO_ROOT, "start_server.jl"))`,
                         "HOST"=>"127.0.0.1", "PORT"=>"8080")
        api = run(pipeline(api_cmd; stdout=stdout, stderr=stderr); wait=false)
        wait_ready(api, "http://127.0.0.1:8080/health", 300)
        # Launch Vite directly so this handle belongs to the serving process.
        vite_cmd = Cmd(`node $vite --host 127.0.0.1 --port 5173 --strictPort`; dir=WEB_DIR)
        web = run(pipeline(vite_cmd; stdout=stdout, stderr=stderr); wait=false)
        url = "http://127.0.0.1:5173/"
        wait_ready(web, url, 30)
        println("Dashboard ready at $url. Press Ctrl+C to stop.")
        if get(ENV, "GFLOWNET_OPEN_BROWSER", "true") == "true"
            opener = Sys.isapple() ? `open $url` : Sys.iswindows() ? `cmd /c start "" $url` : `xdg-open $url`
            try
                run(opener)
            catch err
                err isa InterruptException && rethrow()
                @info "Open $url in a browser"
            end
        end
        while process_running(api) && process_running(web)
            sleep(0.5)
        end
        process_running(api) || error("API server exited with status $(api.exitcode)")
        error("Vite exited with status $(web.exitcode)")
    finally
        try
            stop_child(web)
        finally
            stop_child(api)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    Base.exit_on_sigint(false)  # Deliver Ctrl+C through the cleanup block in script mode.
    try
        main()
    catch err
        err isa InterruptException || rethrow()
    end
end
