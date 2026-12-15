#!/usr/bin/env bash
# Makes the three M0 test assets in $1: two 4 s 1280x720 30 fps clips with sound, and a logo.
set -euo pipefail
out="$1"; mkdir -p "$out"
ffmpeg -loglevel error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=4 -f lavfi -i sine=f=440:d=4 \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$out/clip_a.mp4"
ffmpeg -loglevel error -y -f lavfi -i smptebars=s=1280x720:r=30:d=4 -f lavfi -i sine=f=660:d=4 \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$out/clip_b.mp4"
ffmpeg -loglevel error -y -f lavfi -i color=c=orange:s=400x200 -frames:v 1 "$out/logo.png"
chmod a-w "$out"/*
ls -1 "$out"
