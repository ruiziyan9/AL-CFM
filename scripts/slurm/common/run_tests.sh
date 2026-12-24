# Shared pytest + pre-commit runner (sourced by {arc,bmrc}/run_tests.sh).
source "$(dirname "${BASH_SOURCE[0]}")/resolve_paths.sh"

TESTS=${TESTS:-testing}
MARK=${MARK:-not slow}
EXTRA=${EXTRA:-}

source "$COMMON_ENV"

echo "=== pytest $TESTS -m \"$MARK\" -q $EXTRA"
status=0
# shellcheck disable=SC2086  # TESTS and EXTRA are word-split on purpose
python -m pytest $TESTS -m "$MARK" -q $EXTRA || status=$?

if command -v pre-commit >/dev/null 2>&1; then
  echo "=== pre-commit on the files of the last commit"
  # shellcheck disable=SC2046
  pre-commit run --files $(git diff --name-only --diff-filter=d HEAD~1) \
    || status=$?
fi
echo "=== exit status $status"
exit "$status"
