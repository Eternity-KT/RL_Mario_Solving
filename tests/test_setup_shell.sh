#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
fixture=$(mktemp -d)
mkdir -p "$fixture/scripts" "$fixture/.venv/bin"
cp "$repo/scripts/setup.sh" "$fixture/scripts/"

printf 'export PATH="%s/.venv/bin:$PATH"\n' "$fixture" > "$fixture/.venv/bin/activate"
cat > "$fixture/.venv/bin/python" <<'STUB'
#!/usr/bin/env bash
if [[ ${1:-} == -m && ${2:-} == pytest ]]; then
    exit 7
fi
exit 0
STUB
printf '#!/usr/bin/env bash\nexit 0\n' > "$fixture/.venv/bin/pip"
printf '#!/usr/bin/env bash\nexit 7\n' > "$fixture/.venv/bin/pytest"
chmod +x "$fixture/.venv/bin/"{python,pip,pytest}

status=0
bash "$fixture/scripts/setup.sh" || status=$?
if [[ $status != 7 ]]; then
    printf 'Expected pytest exit 7, got %s (fixture %s)\n' "$status" "$fixture" >&2
    exit 1
fi
printf 'Shell setup propagates pytest failure. Temporary fixture: %s\n' "$fixture"
