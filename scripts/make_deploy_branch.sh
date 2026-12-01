#!/usr/bin/env bash
# Publish a `deploy` branch = current main + the built dashboard (frontend/dist), for hosts without Node.js
# (the Hugging Face Gradio Space clones this branch). Run after every change you want live.
set -euo pipefail
cd "$(dirname "$0")/.."
(cd frontend && npm run build)
tmp=$(mktemp -d)
git worktree add --force -B deploy "$tmp" HEAD
cp -r frontend/dist "$tmp/frontend/dist"
git -C "$tmp" add -f frontend/dist
git -C "$tmp" commit -q -m "Deploy build of $(git rev-parse --short HEAD) (adds frontend/dist)"
git -C "$tmp" push -f -q origin deploy
git worktree remove --force "$tmp"
echo "deploy branch updated from $(git rev-parse --short HEAD)"
