#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp *.sh *.py "$tmp"
cd "$tmp"
for f in *.sh; do bash -n "$f"; done
if bash formal.sh 2>/dev/null; then exit 1; fi
if bash pilot.sh 2>/dev/null; then exit 1; fi
bash pack.sh transfer >expected
digest=$(cut -d' ' -f1 expected)
python3 check_local.py Qwen-transfer.tgz "$digest" >/dev/null
if python3 check_local.py Qwen-transfer.tgz bad 2>/dev/null; then exit 1; fi
echo "$digest" >Qwen-transfer.tgz.local-ok
bash gate.sh transfer
echo x >>Qwen-transfer.tgz
if bash gate.sh transfer; then exit 1; fi
mkdir -p runs/empty/checkpoint-50 reports configs src
touch runs/empty/checkpoint-50/no reports/test.log src/test.py requirements-gpu.txt
bash pack.sh grpo >expected
tar tzf Qwen-grpo.tgz >contents
grep -q 'reports/test.log' contents
if grep -q checkpoint contents; then exit 1; fi
if python3 check_local.py Qwen-grpo.tgz "$(cut -d' ' -f1 expected)" 2>/dev/null; then exit 1; fi
echo 'PASS: stage guards, 16 MiB local readback, wrong SHA, altered archive, log capture, missing training evidence'
