#!/bin/sh
# Puts the folder of "cargo xtask dist" into the layout that appimagetool expects.
# Usage: make_appdir.sh <dist folder> <new AppDir>
set -eu
SOURCE="$1"
APPDIR="$2"
HERE="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
if [ -e "$APPDIR" ]; then
    echo "$APPDIR exists already" >&2
    exit 1
fi
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/doc/mapire" \
    "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp "$SOURCE/mapire" "$SOURCE/mapire-cli" "$APPDIR/usr/bin/"
cp "$SOURCE"/*.txt "$APPDIR/usr/share/doc/mapire/"
cp "$HERE/AppRun" "$APPDIR/AppRun"
chmod +x "$APPDIR/AppRun" "$APPDIR/usr/bin/mapire" "$APPDIR/usr/bin/mapire-cli"
cp "$HERE/mapire.desktop" "$APPDIR/mapire.desktop"
cp "$HERE/mapire.desktop" "$APPDIR/usr/share/applications/mapire.desktop"
cp "$HERE/mapire.png" "$APPDIR/mapire.png"
cp "$HERE/mapire.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/mapire.png"
ln -s mapire.png "$APPDIR/.DirIcon"
