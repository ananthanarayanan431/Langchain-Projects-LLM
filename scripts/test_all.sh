#!/usr/bin/env bash
# Run the offline test suite of every standalone ("own") project.
# No API keys needed: the tests use scripted fake models.
#   ./scripts/test_all.sh            # all projects
#   ./scripts/test_all.sh 05-Agents  # only projects under a stage
set -uo pipefail
cd "$(dirname "$0")/.."

failed=()
while IFS= read -r project; do
  dir=$(dirname "$project")
  [ -d "$dir/tests" ] || [ -d "$dir/evals" ] || continue
  echo "▶ $dir"
  if out=$(cd "$dir" && uv run --quiet pytest -q 2>&1); then
    echo "$out" | tail -1
  else
    echo "$out" | tail -15; failed+=("$dir")
  fi
done < <(find "${1:-.}" -name pyproject.toml -not -path "*/.venv/*" -not -path "./pyproject.toml" -not -path "./shared/*" | sort)

echo
if [ ${#failed[@]} -eq 0 ]; then
  echo "✅ all project test suites passed"
else
  printf '❌ failed: %s\n' "${failed[@]}"; exit 1
fi
