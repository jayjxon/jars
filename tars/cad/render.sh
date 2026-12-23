#!/usr/bin/env bash
# Render every TARS-mini CAD part headless and check it with admesh.
# Usage: nix shell nixpkgs#openscad nixpkgs#admesh -c ./render.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p stl

PARTS="${PARTS:-hip leg foot torso}"
for p in $PARTS; do
  echo "== $p =="
  openscad -o "stl/$p.stl" -D "part=\"$p\"" tars_mini.scad 2>&1 \
    | grep -E 'Simple|Volumes|Facets|WARNING|ERROR' || true
done

if command -v admesh >/dev/null; then
  for f in stl/*.stl; do
    echo "== admesh $f =="
    admesh --info "$f" 2>&1 | grep -Ei \
      'facets|volume|min x|max x|min y|max y|min z|max z|parts|degenerate|nearby|backwards|normals'
  done
fi

if command -v python3 >/dev/null; then
  echo "== STL check =="
  python3 check_stl.py stl/*.stl
fi
