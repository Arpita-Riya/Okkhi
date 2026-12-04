#!/usr/bin/env bash
# Adds okkhi Explorer to the desktop app menu for this user (icon + launcher
# in ~/.local/share). The launcher sources the ROS / workspace setup itself.
#   install_desktop_entry.sh [COLCON_WS]   (default: the workspace this file is in)
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
WS=${1:-}
if [ -z "$WS" ]; then
  d=$SRC
  while [ "$d" != / ] && [ ! -f "$d/install/setup.bash" ]; do d=$(dirname "$d"); done
  [ -f "$d/install/setup.bash" ] || { echo "workspace not found; pass COLCON_WS"; exit 1; }
  WS=$d
fi
ROS_SETUP=/opt/ros/${ROS_DISTRO:-humble}/setup.bash
for s in 16 32 48 64 128 256 512; do
  install -Dm644 "$SRC/png/okkhi_$s.png" "$HOME/.local/share/icons/hicolor/${s}x${s}/apps/okkhi-explorer.png"
done
install -Dm644 "$SRC/okkhi.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/okkhi-explorer.svg"
# Launcher wrapper: desktop Exec lines cannot hold shell syntax.
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/okkhi-explorer-launch" <<WRAP
#!/usr/bin/env bash
source $ROS_SETUP
source $WS/install/setup.bash
exec okkhi-explorer "\$@"
WRAP
chmod +x "$HOME/.local/bin/okkhi-explorer-launch"
sed "s|^Exec=.*|Exec=$HOME/.local/bin/okkhi-explorer-launch|" \
  "$SRC/okkhi-explorer.desktop" > "$HOME/.local/share/applications/okkhi-explorer.desktop"
gtk-update-icon-cache -q "$HOME/.local/share/icons/hicolor" 2>/dev/null || true
update-desktop-database -q "$HOME/.local/share/applications" 2>/dev/null || true
echo "installed: ~/.local/share/applications/okkhi-explorer.desktop"
