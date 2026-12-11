#!/bin/sh
# Rebuild the index inside the container: every directory under /sources/* is imported as markdown, then built.
set -eu
rm -f "$C2L_HOME"/cards/md_*.jsonl   # notes that were deleted; imported sessions stay
for d in /sources/*/; do c2l import markdown "$d" >/dev/null; done
c2l build
