#!/bin/sh
# Copy this repo to another machine (same path there) and build it.
#
#   scripts/deploy.sh desktop          # CPU build
#   scripts/deploy.sh desktop cuda     # CPU build + GPU builds of mandelbrot_hybrid and galaxies
#
# The other machine must have the repo at the same absolute path as this one,
# because mpirun starts programs by path. If the user names differ, a symlink
# there does the trick, e.g. sudo ln -s /home/<them> /home/<you>.
set -eu
host=$1
dir=$(cd "$(dirname "$0")/.." && pwd)

rsync -a --delete --exclude bin --exclude .git --exclude '*.pgm' "$dir/" "$host:$dir/"
if [ "${2:-}" = cuda ]; then
    ssh "$host" "cd '$dir' && make -s && make -s cuda"
else
    ssh "$host" "cd '$dir' && make -s"
fi
echo "built on $host:$dir"
