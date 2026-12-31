#!/bin/bash
# Run a command on the Explorer login node (control only). Usage: cluster.sh '<command>'
M=${MACHINES_SKILL:?set to the machines skill directory}
"$M/scripts/run.sh" ansible explorer -m ansible.builtin.shell -a "$1" 2>&1 | grep -v -i -E 'cryptography|_ssh_agent'
