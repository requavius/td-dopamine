#!/bin/sh
# Install the temporal project to generate its data on this computer.
#
#   curl -LsSf https://getstuffdone.software/install.sh | sh
#
# It installs uv (https://docs.astral.sh/uv/) if it is missing, downloads the project's
# published version into ~/temporal-lab (or $TEMPORAL_LAB), sets up its Python
# environment, and adds a `temporal-lab` command that opens the dashboard here. Run it
# again to update. Everything stays on this computer: nothing is sent anywhere.
set -eu

DIR="${TEMPORAL_LAB:-$HOME/temporal-lab}"
REPO="https://github.com/requavius/td-dopamine.git"
BRANCH="live"
BIN="$HOME/.local/bin"

say() { printf '\033[1m%s\033[0m\n' "$*"; }

case "$(uname -s)" in
    Darwin|Linux) ;;
    *) echo "This installer is for macOS and Linux. On Windows, run it inside WSL."; exit 1 ;;
esac
if ! command -v git >/dev/null 2>&1; then
    echo "git is needed. On macOS run: xcode-select --install   On Linux: install git with your package manager."
    exit 1
fi

if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
elif [ -x "$BIN/uv" ]; then
    UV="$BIN/uv"
else
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    UV="$BIN/uv"
fi

if [ -d "$DIR/.git" ]; then
    say "Updating $DIR"
    git -C "$DIR" fetch -q origin "$BRANCH"
    git -C "$DIR" checkout -q -B "$BRANCH" "origin/$BRANCH"
else
    say "Downloading the project into $DIR"
    git clone -q --branch "$BRANCH" "$REPO" "$DIR"
fi

say "Setting up its Python environment (a few minutes the first time)"
(cd "$DIR" && "$UV" sync -q)

mkdir -p "$BIN" "$HOME/.temporal-lab"
cat > "$BIN/temporal-lab" <<EOF
#!/bin/sh
# Opens the temporal dashboard on this computer (written by install.sh).
# Runs stay on this computer; closing this window stops the dashboard, not the runs.
cd "$DIR" || exit 1
PORT="\${TEMPORAL_LAB_PORT:-8017}"
BOARD="\${TEMPORAL_LAB_BOARD:-8018}"
"$UV" run --no-sync python -m taskboard --port "\$BOARD" --state "\$HOME/.temporal-lab/board.json" \\
    > "\$HOME/.temporal-lab/board.log" 2>&1 &
board=\$!
trap 'kill \$board 2>/dev/null' EXIT INT TERM
TEMPORAL_LOCAL_ADMIN=you TEMPORAL_TASKBOARD="http://127.0.0.1:\$BOARD" \\
TEMPORAL_DATA="\$HOME/.temporal-lab/play" \\
    "$UV" run --no-sync python -m temporal.app.web --host 127.0.0.1 --port "\$PORT" &
web=\$!
sleep 3
url="http://127.0.0.1:\$PORT/#/generate"
echo "The dashboard is at \$url  (Ctrl-C to close it)"
if command -v open >/dev/null 2>&1; then open "\$url"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "\$url"; fi
wait \$web
EOF
chmod +x "$BIN/temporal-lab"

say "Done."
case ":$PATH:" in
    *":$BIN:"*) echo "Run: temporal-lab" ;;
    *) echo "Run: $BIN/temporal-lab   (or open a new terminal and run temporal-lab)" ;;
esac
