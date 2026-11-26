#!/usr/bin/env bash
# Put the newest commit on the `live` branch on the public website.
#
# Runs on the server from ~/temporal-web, a clone of the GitHub repo. If `live` has moved,
# it checks the new commit out, installs its dependencies and runs the regression tests.
# Only if they pass does it restart the web app; otherwise it goes back to the commit
# that was running. A restart ends every game in progress, so nothing restarts while
# `live` stays put. The temporal-deploy timer runs this every 10 minutes.
set -eu
cd "$HOME/temporal-web"
UV="$HOME/.local/bin/uv"

git fetch -q origin live
old=$(git rev-parse HEAD)
new=$(git rev-parse origin/live)
[ "$old" = "$new" ] && exit 0

echo "deploying $(git log -1 --format='%h %s' "$new")"
git checkout -q --detach "$new"
if "$UV" sync --frozen -q && "$UV" run --frozen pytest -q -p no:cacheprovider; then
    systemctl --user restart temporal-web
    echo "live at ${new:0:7}"
else
    echo "tests failed; staying on ${old:0:7}" >&2
    git checkout -q --detach "$old"
    "$UV" sync --frozen -q
    exit 1
fi
