#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  printf 'Usage: %s IMAGE\n' "$0" >&2
  exit 2
fi
image=$1

if ! command -v docker >/dev/null 2>&1; then
  printf 'Docker is required for this inspection.\n' >&2
  exit 1
fi

docker image inspect "$image" \
  --format 'User={{json .Config.User}} Entrypoint={{json .Config.Entrypoint}} Cmd={{json .Config.Cmd}}'

printf '\nInspecting user and selected files (NIM will not be started):\n'
docker run --rm --entrypoint /bin/sh "$image" -ec '
  id
  if command -v getent >/dev/null 2>&1; then
    getent passwd 10000 || true
    getent group 10000 || true
  fi
  ls -ld /opt/nim /opt/nim/workspace /opt/nim/.cache 2>/dev/null || true
  if [ -r /opt/nim/start_server.sh ]; then
    printf "\nFirst 160 lines of /opt/nim/start_server.sh:\n"
    sed -n "1,160p" /opt/nim/start_server.sh
  fi
  if [ -d /usr/local/lib/python3.12/dist-packages/nemotron_transcribe ]; then
    printf "\nFound nemotron_transcribe Python package.\n"
    ls -la /usr/local/lib/python3.12/dist-packages/nemotron_transcribe | head -40
  fi
'
