#!/bin/bash
# The OMERO server for integration tests, at 127.0.0.2:4064 (root / omero) with
# OMERO.web at http://127.0.0.2:4080.
#
# It runs the packaged stack (src/omero_screen/local_server/compose.yml) as its
# own compose project, so its containers and volumes are separate from the dev
# server (docker-compose.yml) and from `omero-screen server`.
#
# OMERO_TEST_SERVER_TIMEOUT: seconds to wait for a login (default 600; the first
# start initialises the database).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="omero-screen-test"
HOST="127.0.0.2"
TIMEOUT="${OMERO_TEST_SERVER_TIMEOUT:-600}"
# Read by compose.yml: the address its ports are published on.
export OMERO_SCREEN_SERVER_BIND="$HOST"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

# `docker compose`, else a standalone `docker-compose` (v2 or later).
find_compose() {
    if docker compose version >/dev/null 2>&1; then
        COMPOSE=(docker compose)
    elif command -v docker-compose >/dev/null 2>&1; then
        COMPOSE=(docker-compose)
        case "$(docker-compose version --short 2>/dev/null)" in
            1.*) die "docker-compose v1 cannot read the compose file; install the Docker Compose plugin (docker compose)" ;;
        esac
    else
        die "Docker Compose not found; install Docker Desktop, or Docker Engine with the compose plugin"
    fi
}

compose() {
    "${COMPOSE[@]}" -f "$ROOT/src/omero_screen/local_server/compose.yml" -p "$PROJECT" "$@"
}

# Whether this project's own OMERO.server runs and holds $HOST:4064. A login
# alone does not show that: another server published on all interfaces answers
# on $HOST too.
is_running() {
    [ "$(compose port omeroserver 4064 2>/dev/null)" = "$HOST:4064" ]
}

# macOS only has 127.0.0.1 on its loopback interface; Linux has all of 127/8.
check_address() {
    [ "$(uname)" = Darwin ] || return 0
    ifconfig lo0 | grep -qw "inet $HOST" \
        || die "$HOST does not exist on this Mac. Add it (once per boot) with: sudo ifconfig lo0 alias $HOST"
}

# Name the container that blocks our ports, rather than leave it to a bind error.
check_ports() {
    local port name
    for port in 4063 4064 4080; do
        for name in $(docker ps --filter "publish=$port" --format '{{.Names}}'); do
            case "$name" in "$PROJECT"-*) continue ;; esac
            if docker port "$name" | grep -qE -- "-> (0\.0\.0\.0|127\.0\.0\.2):$port\$"; then
                die "container $name already uses port $port on $HOST (published on all interfaces?).
If it is the dev server, bind it to one address so both can run:
    OMERO_DEV_BIND=127.0.0.1 docker compose up -d database omeroserver"
            fi
        done
    done
}

# One login as root. Exit status 3: OMERO is not ready; any other failure is a
# problem with the Python environment.
try_login() {
    uv run --no-sync --project "$ROOT" python -c '
import sys
from omero_screen.local_server import can_login
sys.exit(0 if can_login(sys.argv[1]) else 3)' "$HOST"
}

wait_for_server() {
    local end=$((SECONDS + TIMEOUT)) output status
    echo "Waiting for OMERO to accept a login on $HOST:4064 ..."
    while :; do
        output=$(try_login 2>&1)
        status=$?
        # Checked after the login, so a success can only be our own server's.
        is_running || die "the test server's container is not running on $HOST:4064; see: docker logs $PROJECT-omeroserver-1"
        if [ "$status" -eq 0 ]; then
            echo "OMERO test server is ready: $HOST:4064, web http://$HOST:4080 (root / omero)"
            return 0
        elif [ "$status" -ne 3 ]; then
            die "the login check could not run (uv sync --dev in $ROOT?):
$output"
        fi
        [ "$SECONDS" -lt "$end" ] \
            || die "OMERO did not accept a login within $TIMEOUT s; see: docker logs $PROJECT-omeroserver-1"
        sleep 5
    done
}

start() {
    check_address
    if is_running; then
        echo "Test server is already running"
    else
        check_ports
        echo "Starting test server..."
        compose up -d || die "the test server did not start (see above)"
    fi
    wait_for_server
}

stop() {
    compose down || die "could not stop the test server (see above)"
    echo "Test server stopped; its data is kept"
}

status() {
    docker info >/dev/null 2>&1 || die "Docker is not running, or your user may not use it"
    if is_running; then
        echo "Test server is running on $HOST:4064"
    else
        echo "Test server is not running"
    fi
}

case "${1:-}" in
    start | stop | status)
        find_compose
        "$1"
        ;;
    restart)
        find_compose
        stop
        start
        ;;
    *)
        echo "Usage: $0 {start|stop|status|restart}" >&2
        exit 1
        ;;
esac
