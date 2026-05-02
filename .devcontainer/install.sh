#!/usr/bin/env bash
# CLI helper — adds `devc` command to PATH
# Usage: .devcontainer/install.sh self-install

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(dirname "$SCRIPT_DIR")"
DEVC_TARGET="$HOME/.local/bin/devc"

devc_up()    { devcontainer up --workspace-folder "$WORKSPACE"; }
devc_exec()  { devcontainer exec --workspace-folder "$WORKSPACE" -- "$@"; }
devc_build() { devcontainer build --workspace-folder "$WORKSPACE"; }
devc_stop()  { docker stop "$(docker ps -q --filter "label=devcontainer.local_folder=$WORKSPACE")"; }

self_install() {
  mkdir -p "$HOME/.local/bin"
  cat > "$DEVC_TARGET" <<'EOF'
#!/usr/bin/env bash
WORKSPACE="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
case "${1:-}" in
  up)    devcontainer up --workspace-folder "$WORKSPACE" ;;
  exec)  shift; devcontainer exec --workspace-folder "$WORKSPACE" -- "$@" ;;
  build) devcontainer build --workspace-folder "$WORKSPACE" ;;
  stop)  docker stop "$(docker ps -q --filter "label=devcontainer.local_folder=$WORKSPACE")" ;;
  *)     echo "Usage: devc [up|exec|build|stop]" ;;
esac
EOF
  chmod +x "$DEVC_TARGET"
  echo "✓ devc installed to $DEVC_TARGET"
  echo "  Ensure ~/.local/bin is in your PATH."
}

case "${1:-}" in
  self-install) self_install ;;
  up)    devc_up ;;
  exec)  shift; devc_exec "$@" ;;
  build) devc_build ;;
  stop)  devc_stop ;;
  *)     echo "Usage: $0 [self-install|up|exec|build|stop]" ;;
esac
