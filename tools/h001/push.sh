#!/bin/bash
# Copy tools/h001 to the cluster scratch directory.
cd "$(dirname "$0")"
# VERSION is the commit the jobs' code comes from; results carry it
[ -z "$(git status --porcelain -- .)" ] || { echo "commit tools/h001 first" >&2; exit 1; }
git log -1 --format=%h -- . > VERSION
trap 'rm -f VERSION' EXIT
b=$(COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ -czf - . | base64 | tr -d '\n')
./cluster.sh "mkdir -p /scratch/\$USER/research-basalt/h001/code && cd /scratch/\$USER/research-basalt/h001/code && echo $b | base64 -d | tar -xzf -"
