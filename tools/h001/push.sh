#!/bin/bash
# Copy tools/h001 to the cluster scratch directory.
cd "$(dirname "$0")"
b=$(COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ -czf - . | base64 | tr -d '\n')
./cluster.sh "mkdir -p /scratch/\$USER/research-basalt/h001/code && cd /scratch/\$USER/research-basalt/h001/code && echo $b | base64 -d | tar -xzf -"
