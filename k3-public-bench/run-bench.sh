#!/bin/sh
# Reproducible speed benchmark for Kimi K3 on deltafin (Apple silicon, SSD-streamed experts).
# Runs the public 17-token "France" prompt 3x and the 200-token prompt of record 2x, cold (no resident engine),
# checks text identity against the texts of record, and writes results/RESULTS.md.
# Usage: sh run-bench.sh [path/to/deltafin]   (defaults to ../target/release/deltafin)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); DF=${1:-$HERE/../target/release/deltafin}
. "$HERE/env.sh"
[ -x "$DF" ] && [ -f "$DF" ] || {
  printf 'deltafin binary is not executable: %s\nBuild with cargo build --release or pass the binary path.\n' "$DF" >&2
  exit 1
}
[ -d "$DELTAFIN_ROOT/k3-experts" ] || { echo "model root not found: DELTAFIN_ROOT=$DELTAFIN_ROOT (export DELTAFIN_ROOT or edit env.sh)"; exit 1; }
OUT_ROOT=${DELTAFIN_BENCH_OUT:-$HERE/../bench-results}
mkdir -p "$OUT_ROOT" || exit 1
OUT=$(mktemp -d "$OUT_ROOT/deltafin.XXXXXX") || exit 1
TS=$(date '+%Y-%m-%d %H:%M')
printf 'Benchmark logs and report: %s\n' "$OUT"
measure_arm() {
  python3 - "$1" "$2" "$3" "$4" "$HERE/results/text-of-record-$2.txt" <<'PYARM'
import hashlib
import math
from pathlib import Path
import re
import sys

tag, count, log, output, reference = sys.argv[1:]
text = Path(output).read_bytes().replace(b"\n", b"")
expected = Path(reference).read_bytes().replace(b"\n", b"")
stats = []
census = []
wall = None

def reject(reason):
    sys.exit(f"{tag}: {reason}; no result recorded (see {log})")

for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
    if line.startswith("[stats] generated="):
        match = re.match(r"^\[stats\] generated=(\d+) elapsed=(\d+(?:\.\d+)?)s\s", line)
        if match is None:
            reject("could not read engine timing")
        stats.append((int(match[1]), float(match[2])))
    elif line.startswith("[native] host="):
        census.append(re.search(r"(?:^|\s)lazy-missing=0(?:\s|$)", line) is not None)
    elif line.startswith("WALL_SECONDS="):
        wall = float(line.split("=", 1)[1])

if census != [True]:
    reject("expected one startup census with lazy-missing=0")
if len(stats) < 2 or stats[0][0] != 1 or stats[-1][0] != int(count):
    reject(f"expected first-token timing and exactly {count} generated tokens")
first, final = stats[0][1], stats[-1][1]
if not (0 < first < final) or wall is None or not (math.isfinite(wall) and wall > 0):
    reject("invalid elapsed times")
if text != expected:
    reject("output differs from the text of record")

generated = stats[-1][0]
steady = (generated - 1) / (final - first)
inclusive = generated / final
digest = hashlib.md5(text).hexdigest()[:12]
print(tag, generated, f"{steady:.4f}", f"{inclusive:.4f}", f"{generated / wall:.3f}", f"{wall:.0f}", digest)
PYARM
}
rows=
run() { tag=$1; tokens=$2; prompt=$3
  for path in "$K3_EXPERT_DIR_B" "$K3_EXPERT_HOT_DIR" "$K3_EXPERT_DIR_C"; do
    [ ! -L "$path" ] && [ -d "$path" ] && [ -r "$path" ] && [ -x "$path" ] || {
      printf 'Benchmark expert path must be a readable non-symlink directory: %s\n' "$path" >&2
      exit 1
    }
  done
  pgrep -x deltafin >/dev/null && { echo "a deltafin process is already running; benchmarks must run cold"; exit 1; }
  t0=$(python3 -c "import time; print(time.time())")
  caffeinate -is "$DF" run --model-root "$DELTAFIN_ROOT" --stats --max-new "$tokens" --prompt "$prompt" > "$OUT/$tag.txt" 2> "$OUT/$tag.log"
  rc=$?
  t1=$(python3 -c "import time; print(time.time())"); python3 -c "print('WALL_SECONDS=%.3f' % ($t1 - $t0))" >> "$OUT/$tag.log"
  # Fail closed: an engine error (missing expert volumes, census incomplete) must
  # stop the benchmark, not be recorded as an empty row.
  if [ "$rc" -ne 0 ] || ! grep -q '^\[stats\] generated=' "$OUT/$tag.log"; then
    echo "$tag: engine run failed (exit $rc); last lines of $OUT/$tag.log:"; grep -vE '^\s*$' "$OUT/$tag.log" | tail -5
    echo "no result recorded; check DELTAFIN_ROOT and the expert volumes named in env.sh"; exit 1
  fi
  measurement=$(measure_arm "$tag" "$tokens" "$OUT/$tag.log" "$OUT/$tag.txt") || exit 1
  rows="$rows
$measurement"
  printf '%s: verified %s tokens against the text of record\n' "$tag" "$tokens"
}
echo "deltafin speed benchmark  $TS  $(sysctl -n machdep.cpu.brand_string)  $(sw_vers -productVersion)"
for i in 1 2 3; do run FRANCE_$i 17 "The capital of France is"; done
for i in 1 2;   do run RECORD_$i 200 "The three main financial statements are"; done
python3 - "$OUT" "$TS" "$rows" <<'PYREPORT'
import statistics
import sys
from pathlib import Path

out, ts, measurements = sys.argv[1:]
rows = []
france = []
record = []
for line in measurements.strip().splitlines():
    tag, generated, steady, inclusive, wall_rate, wall, digest = line.split()
    rows.append(f"| {tag} | {generated} | {steady} | {inclusive} | {wall_rate} ({wall} s) | {digest} | identical |")
    (france if tag.startswith("FRANCE") else record).append(float(steady))

md = f"""# Results — {ts}

| arm | tokens | steady tok/s | engine-inclusive tok/s | fresh-process wall tok/s (wall) | text md5 | vs text of record |
|---|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

- France (17 tokens, 3 runs): median **{statistics.median(france):.4f}** steady tok/s, best {max(france):.4f}.
- Prompt of record (200 tokens, 2 runs): {record[0]:.4f} / {record[1]:.4f} steady tok/s.
- Texts of record: results/text-of-record-17.txt and results/text-of-record-200.txt (comparison ignores line breaks).
"""
Path(out, "RESULTS.md").write_text(md, encoding="utf-8")
print(md)
PYREPORT
