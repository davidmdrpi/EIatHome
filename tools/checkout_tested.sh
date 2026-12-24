#!/usr/bin/env bash
# Checks out web/ as pages.yml publishes it: the newest commit on main that passed the Tests
# workflow, with main's own copy of the data files that the ingestion jobs commit.
#
# Run it in a full checkout of main, with GH_TOKEN and GITHUB_REPOSITORY set. PASSED may name a
# commit whose run has just passed, in case the list of runs doesn't show it yet.
set -euo pipefail

DATA=(web/data/community_results.json web/data/pilot_status.json)

main=$(git rev-parse HEAD)
tested=$(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/tests.yml/runs?branch=main&event=push&status=success&per_page=1" --jq '.workflow_runs[0].head_sha // empty')
if [ -n "${PASSED:-}" ] && { [ -z "$tested" ] || git merge-base --is-ancestor "$tested" "$PASSED"; }; then
  tested=$PASSED
fi
if [ -z "$tested" ]; then
  echo "No commit on main has passed the tests, so there is nothing to publish." >&2
  exit 1
fi
if ! git merge-base --is-ancestor "$tested" "$main"; then
  echo "$tested passed the tests but isn't on main any more." >&2
  exit 1
fi

git checkout --quiet --detach "$tested"
git checkout --quiet "$main" -- "${DATA[@]}"
echo "Publishing $tested, with the recorded results from $main."
