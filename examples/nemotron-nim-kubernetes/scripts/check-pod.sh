#!/usr/bin/env bash
set -euo pipefail

namespace=${NIM_NAMESPACE:-nemotron-asr}
deployment=${NIM_DEPLOYMENT:-nemotron-transcribe}

if ! command -v kubectl >/dev/null 2>&1; then
  printf 'kubectl is required.\n' >&2
  exit 1
fi

# Does not show environment variables, which may contain credentials.
kubectl -n "$namespace" exec "deployment/$deployment" -c nim -- /bin/sh -eu -c '
  printf "Identity: "; id
  [ "$(id -u)" = 10000 ]
  [ "$(id -g)" = 10000 ]
  [ "$(id -un)" = runner ]
  [ "$(id -gn)" = runner ]

  root_options=$(awk '\''$5 == "/" {print $6; exit}'\'' /proc/self/mountinfo)
  printf "Root mount options: %s\n" "$root_options"
  case ",$root_options," in
    *,ro,*) printf "Root filesystem: read-only\n" ;;
    *) printf "FAIL: root mount not confirmed read-only\n" >&2; exit 1 ;;
  esac

  printf "Open-file limit: "; ulimit -n
  printf "Temporary storage:\n"; df -h /tmp
  printf "Writable mounts (review runtime-provided mounts too):\n"
  awk '\''$4 ~ /(^|,)rw(,|$)/ {print $2, $3, $4}'\'' /proc/mounts

  check_file="/tmp/.nim-exec-check-$$"
  trap '\''rm -f "$check_file"'\'' EXIT HUP INT TERM
  printf "#!/bin/sh\nexit 0\n" > "$check_file"
  chmod 700 "$check_file"
  if "$check_file"; then
    printf "A test script executed from /tmp.\n"
  else
    printf "WARNING: cannot execute a test script from /tmp; review mount policy and JIT needs.\n" >&2
  fi
'

printf '\nThese checks do not prove successful inference or audit every attempted write.\n'
