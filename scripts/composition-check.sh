#!/usr/bin/env bash

# Run every available composition-quality gate without stopping at the first
# failure. Architecture failures remain visible; this script never weakens a
# contract to make the aggregate result green.

set -u

overall_status=0

run_step() {
    local name="$1"
    shift

    printf '\n== %s ==\n' "$name"
    if "$@"; then
        printf 'PASS: %s\n' "$name"
    else
        local exit_code=$?
        printf 'FAIL: %s (exit %s)\n' "$name" "$exit_code" >&2
        if [ "$overall_status" -eq 0 ]; then
            overall_status="$exit_code"
        fi
    fi
}

run_pytest_directory() {
    local name="$1"
    local directory="$2"
    local test_file

    test_file="$(find "$directory" -type f \( -name 'test_*.py' -o -name '*_test.py' \) -print -quit 2>/dev/null)"
    if [ -z "$test_file" ]; then
        printf '\nSKIP: %s (no test files under %s)\n' "$name" "$directory"
        return 0
    fi

    run_step "$name" uv run --frozen pytest "$directory" -q --tb=short
}

run_step "architecture contracts" uv run --frozen lint-imports --no-cache
run_pytest_directory "composition tests" tests/composition
run_pytest_directory "contract tests" tests/contracts
run_pytest_directory "integration tests" tests/integration

if [ "$overall_status" -ne 0 ]; then
    printf '\nComposition quality checks failed (first exit %s).\n' "$overall_status" >&2
else
    printf '\nComposition quality checks passed.\n'
fi

exit "$overall_status"
