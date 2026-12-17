# The pinned launcher resets PATH, then uses `exec vllm`. Bash exec does not
# invoke shell functions, so intercept only that exact command at the external
# OICM launch boundary. All other exec operations use the Bash builtin.
exec() {
    if [ "${1:-}" = vllm ]; then
        shift
        builtin exec python3 -B /app/oicm/exec_server.py "$@"
    fi
    builtin exec "$@"
}
export -f exec
