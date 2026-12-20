# Helpers for scripted terminal recordings (sourced by the step scripts).
# Each command is "typed" with a small delay, then actually executed,
# so the recording shows real output.

PROMPT_USER="${PROMPT_USER:-user}"
TYPE_DELAY="${TYPE_DELAY:-0.04}"

prompt() {
    local env=""
    [ -n "$CAST_ENV" ] && env="($CAST_ENV) "
    printf '%s\033[1;32m%s\033[0m:\033[1;34m%s\033[0m$ ' "$env" "$PROMPT_USER" "${PWD/#$HOME/\~}"
}

type_out() {
    local text="$1" i
    for ((i = 0; i < ${#text}; i++)); do
        printf '%s' "${text:i:1}"
        sleep "$TYPE_DELAY"
    done
}

# Show a comment line (not executed).
say() {
    prompt
    printf '\033[2m'
    type_out "# $1"
    printf '\033[0m\n'
    sleep 0.8
}

# Type a command, then run it.
run() {
    prompt
    type_out "$1"
    sleep 0.4
    printf '\n'
    eval "$1"
    sleep 1
}

# Like run, but show $HOME as ~ in the output (for commands that print paths).
run_tidy() {
    prompt
    type_out "$1"
    sleep 0.4
    printf '\n'
    eval "$1" 2>&1 | sed "s|$HOME|~|g"
    sleep 1
}

finish() {
    prompt
    sleep 2
    printf '\n'
}
