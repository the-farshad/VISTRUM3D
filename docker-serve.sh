#!/usr/bin/env bash
# Serve the web interface of the Docker image `vistrum` (built with
# `docker build -t vistrum .`) for a project folder, on the first free port
# from 8080. Further options go to `docker run`, for example --gpus all.
#
#   ./docker-serve.sh [folder] [docker run options]
set -e
dir=$(cd "${1:-.}" && pwd)
[ $# -gt 0 ] && shift
port=8080
# A port is in use when something on this computer accepts connections on it.
while (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; do
    port=$((port + 1))
done
# The container listens on the same port, so the address it prints is the
# one to open.
exec docker run --rm --init --pull never -p "127.0.0.1:$port:$port" -v "$dir:/work" "$@" \
    vistrum serve --root /work --host 0.0.0.0 --localhost-only --port "$port"
