#!/bin/bash
set -euo pipefail
name="Qwen-$1.tgz"
if [[ ! -s "$name" || ! -s "$name.local-ok" ]]; then
 echo "Missing verified local backup for $name" >&2
 exit 1
fi
test "$(sha256sum "$name" | cut -d' ' -f1)" = "$(cat "$name.local-ok")"
