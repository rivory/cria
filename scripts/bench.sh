#!/usr/bin/env bash
# Run cria's Go benchmarks several times and summarize or compare the results.
# Needs only go and awk. One timing is noise on a laptop; a median over several runs and the
# spread between them tell you whether a difference is real.
#
#   scripts/bench.sh run [-n COUNT] [-t BENCHTIME] [-b REGEX] > results.txt
#   scripts/bench.sh summary results.txt
#   scripts/bench.sh compare before.txt after.txt
#
# Typical use, to measure a change:
#   git stash / checkout the base;   scripts/bench.sh run > before.txt
#   apply the change;                scripts/bench.sh run > after.txt
#   scripts/bench.sh compare before.txt after.txt
#
# The decode benchmarks need the SmolLM2 model (scripts/fetch-test-models.sh --all); without it they
# are skipped. Close other programs and keep the laptop plugged in for steadier numbers.
set -euo pipefail

cd "$(dirname "$0")/.."

usage() {
  sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
  exit 2
}

cmd_run() {
  local count=10 benchtime=50x regex=.
  while getopts "n:t:b:" opt; do
    case $opt in
      n) count=$OPTARG ;;
      t) benchtime=$OPTARG ;;
      b) regex=$OPTARG ;;
      *) usage ;;
    esac
  done
  echo "# date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# commit: $(git rev-parse --short HEAD)$(git diff --quiet HEAD 2>/dev/null || echo '+dirty')"
  echo "# go: $(go version)"
  echo "# machine: $(uname -sm), $(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //' || echo unknown)"
  echo "# settings: count=$count benchtime=$benchtime bench=$regex"
  local load cpus
  load=$(uptime | sed 's/.*load averages*: *//' | awk '{print $1}' | tr -d ',')
  cpus=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
  echo "# load: ${load} on ${cpus} cpus"
  if awk -v l="$load" -v c="$cpus" 'BEGIN { exit !(l > c / 2) }'; then
    echo "warning: load average ${load} on ${cpus} cpus: the machine is busy, expect noisy timings (compare best-of, not medians)" >&2
  fi
  go test -run '^$' -bench "$regex" -benchtime "$benchtime" -count "$count" -benchmem . 2>&1 \
    | grep -E '^Benchmark.*ns/op' || true
}

# awk helpers: human-readable durations, median and spread of a series of runs.
AWK_FUNCS='
function human(ns) {
  if (ns >= 1e9) return sprintf("%.2f s", ns / 1e9)
  if (ns >= 1e6) return sprintf("%.2f ms", ns / 1e6)
  if (ns >= 1e3) return sprintf("%.2f us", ns / 1e3)
  return sprintf("%.0f ns", ns)
}
function sortvals(arr, n,   i, j, t) {
  for (i = 2; i <= n; i++) { t = arr[i]; for (j = i - 1; j >= 1 && arr[j] > t; j--) arr[j + 1] = arr[j]; arr[j + 1] = t }
}
function stats(prefix,   n, i, tmp) {
  n = cnt[prefix]
  for (i = 1; i <= n; i++) tmp[i] = val[prefix, i]
  sortvals(tmp, n)
  S_n = n; S_min = tmp[1]; S_max = tmp[n]
  S_med = (n % 2) ? tmp[(n + 1) / 2] : (tmp[n / 2] + tmp[n / 2 + 1]) / 2
  S_spread = (S_med > 0) ? (S_max - S_min) / S_med * 100 : 0
}
'

cmd_summary() {
  [ $# -eq 1 ] || usage
  grep '^#' "$1" || true
  echo
  awk "$AWK_FUNCS"'
/^Benchmark/ && /ns\/op/ {
  name = $1; sub(/-[0-9]+$/, "", name)
  for (i = 2; i <= NF; i++) {
    if ($(i + 1) == "ns/op") ns = $i
    if ($(i + 1) == "allocs/op") al = $i
  }
  if (!(name in seen)) { seen[name] = 1; order[++nnames] = name }
  cnt[name]++; val[name, cnt[name]] = ns; allocs[name] = al
}
  END {
    printf "%-48s %4s %11s %11s %11s %8s %7s\n", "benchmark", "runs", "median", "min", "max", "spread", "allocs"
    for (k = 1; k <= nnames; k++) {
      nm = order[k]; stats(nm)
      printf "%-48s %4d %11s %11s %11s %7.1f%% %7s\n", nm, S_n, human(S_med), human(S_min), human(S_max), S_spread, (nm in allocs ? allocs[nm] : "-")
    }
  }' <(grep -E '^Benchmark.*ns/op' "$1")
}

cmd_compare() {
  [ $# -eq 2 ] || usage
  echo "before: $1   after: $2"
  echo "median: '~' = the change is within the run-to-run spread, i.e. indistinguishable from noise"
  echo "best-of: change of the fastest run of each side; the least noise-sensitive figure on a busy machine"
  echo
  awk "$AWK_FUNCS"'
  FNR == 1 { file++ }
  /^Benchmark/ && /ns\/op/ {
    name = $1; sub(/-[0-9]+$/, "", name)
    for (i = 2; i <= NF; i++) { if ($(i + 1) == "ns/op") ns = $i; if ($(i + 1) == "allocs/op") al = $i }
    key = file SUBSEP name
    if (!(name in seen)) { seen[name] = 1; order[++nnames] = name }
    c[key]++; v[key, c[key]] = ns; a[key] = al
  }
  function med(key,   n, i, tmp, lo, hi) {
    n = c[key]; for (i = 1; i <= n; i++) tmp[i] = v[key, i]
    sortvals(tmp, n); lo = tmp[1]; hi = tmp[n]; M_min = lo
    M_med = (n % 2) ? tmp[(n + 1) / 2] : (tmp[n / 2] + tmp[n / 2 + 1]) / 2
    M_spread = (M_med > 0) ? (hi - lo) / M_med * 100 : 0
  }
  END {
    printf "%-48s %11s %11s %9s %9s   %s\n", "benchmark", "before", "after", "median", "best-of", "allocs"
    for (k = 1; k <= nnames; k++) {
      nm = order[k]; k1 = 1 SUBSEP nm; k2 = 2 SUBSEP nm
      if (!(k1 in c) || !(k2 in c)) continue
      med(k1); m1 = M_med; s1 = M_spread; b1 = M_min
      med(k2); m2 = M_med; s2 = M_spread; b2 = M_min
      d = (m2 - m1) / m1 * 100
      noise = (s1 > s2) ? s1 : s2
      ad = d < 0 ? -d : d
      verdict = (ad <= noise) ? "~" : sprintf("%+.1f%%", d)
      bd = (b2 - b1) / b1 * 100
      printf "%-48s %11s %11s %9s %+8.1f%%   %s -> %s\n", nm, human(m1), human(m2), verdict, bd, a[k1], a[k2]
    }
  }' "$1" "$2"
}

[ $# -ge 1 ] || usage
sub=$1
shift
case $sub in
  run) cmd_run "$@" ;;
  summary) cmd_summary "$@" ;;
  compare) cmd_compare "$@" ;;
  *) usage ;;
esac
