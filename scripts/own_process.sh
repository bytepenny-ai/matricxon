# Sourced by start.sh, stop.sh and status.sh: is a saved pid really this install's Matricxon? After a crash or
# reboot a pid file can name a number the system gave to another program (an editor, a browser), which must never be
# stopped or taken for Matricxon. Needs PROJECT_DIR set.

# A process's working folder: /proc on Linux, lsof on macOS.
process_cwd() {
    if [ -e "/proc/$1/cwd" ]; then
        readlink "/proc/$1/cwd" 2>/dev/null
    else
        lsof -a -p "$1" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p'
    fi
}

# True when the pid runs Matricxon (uvicorn app.main) from this install's folder.
is_own_matricxon() {
    local pid="$1"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 1
    ps -o args= -p "$pid" 2>/dev/null | grep -q "app.main" || return 1
    [ "$(process_cwd "$pid")" = "$(cd "$PROJECT_DIR" && pwd -P)" ]
}
