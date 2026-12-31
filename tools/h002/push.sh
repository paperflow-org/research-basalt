#!/bin/bash
# Copy tools/h002 to the cluster scratch directory. Needs MACHINES_SKILL (see tools/h001/cluster.sh).
cd "$(dirname "$0")"
[ -z "$(git status --porcelain -- .)" ] || { echo "commit tools/h002 first" >&2; exit 1; }
v=$(git log -1 --format=%h -- .)
b=$(COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ -czf - . | base64 | tr -d '\n')
../h001/cluster.sh "mkdir -p /scratch/\$USER/research-basalt/h002/code && cd /scratch/\$USER/research-basalt/h002/code && echo $b | base64 -d | tar -xzf - && echo $v > VERSION"
