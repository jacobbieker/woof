#!/bin/bash
# link_worktree_targets.sh [SRC_CHECKOUT] [DST_WORKTREE]
#
# A fresh `git worktree` has no built native bridges: the cargo `target/` directories under tools/ are
# untracked, so tests that need the CPU preprocessing bridge (grib1_bridge, rustwx, rw_wps, ...) fail with a
# missing-library error there.  This links every built tools/*/target (and tools/*/*/target) of an already
# built checkout into the worktree, instead of a 30-minute `pixi run build-native`.
#
# SRC_CHECKOUT defaults to the first checkout `git worktree list` names that has tools/grib1_bridge/target;
# DST_WORKTREE defaults to the current directory.  Existing paths are left alone.  The link points at the
# source checkout's build, so it reflects that checkout's sources: rebuild (`pixi run build-native`) when
# the bridge sources differ.
set -eu
dst=${2:-$PWD}
src=${1:-}
if [ -z "$src" ]; then
  for w in $(git -C "$dst" worktree list --porcelain | sed -n 's/^worktree //p'); do
    if [ "$w" != "$(cd "$dst" && pwd -P)" ] && [ -d "$w/tools/grib1_bridge/target" ]; then src=$w; break; fi
  done
fi
[ -n "$src" ] && [ -d "$src/tools" ] || { echo "link_worktree_targets: no built checkout found; pass SRC_CHECKOUT" >&2; exit 1; }
n=0
for t in "$src"/tools/*/target "$src"/tools/*/*/target; do
  [ -d "$t" ] || continue
  rel=${t#"$src"/}
  if [ ! -e "$dst/$rel" ] && [ -d "$dst/$(dirname "$rel")" ]; then ln -s "$t" "$dst/$rel"; n=$((n + 1)); fi
done
echo "link_worktree_targets: linked $n target directories from $src"
