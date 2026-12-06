#!/usr/bin/env bash
# run_v3_fleet.sh — harness-v3 Meep jobs on the Spot batch fleet (#1428).
#
# The job script of a `repo-script` submission (2am#6381). From a checkout of
# this repository, with 2am checked out beside it:
#
#   2am/infra/aws/repo-script-submit.py --source-dir . --commit <sha> \
#     --script benchmarks/fdtd_density_baseline/meep_runs/v3/run_v3_fleet.sh \
#     --shard audit --shard parity \
#     --output benchmarks/fdtd_density_baseline/meep_runs/v3 \
#     --image-profile heavy --requirements '' \
#     --repo 2AMLogic/geode-fem --issue 1428 --timeout 6600 \
#     --max-launch-attempts 2 --wait-for-capacity 600 --out <dir>
#
#   the same, with one shard:
#     --shard "run c_opt_bent_R2.5 2.5 16 --after-source 1200 --check-interval 600 --max-checks 6 --loss-model conductivity"
#
# The fleet starts one x86_64 Spot instance per shard and its runner executes
# this file from the source root as root. Nothing runs on the dispatch host, and
# the instance holds no credential: the tree arrived as a tarball. Which
# --image-profile can host a stage is the fleet's decision, not this file's:
# `heavy` (64 GiB, 2 h cap) takes `audit` and `parity`; a production solve needs
# `heavylong` (128 GiB, 8 h cap).
#
# Stages (records go to --out, default this directory):
#   audit    optimized outline (dump `moved`, port from the dump), bent, R2.5, --audit-only:
#            Meep's own chi1inv read against the layout. Then the dump's `base`
#            outline with v2's port rule. Then 150 steps of the optimized board
#            at 8 and at 16 ranks (seconds per step).
#   parity   the initial geometry through v2 and through v3 (`base` outline,
#            config port): two short solves side by side, 8 ranks each, compared.
#   run <tag> <res> <ranks> [v2 args...]
#            production solve of the optimized outline; record <tag>.json
#
# Every stage installs the pinned environment under the job directory, outside
# the tree. With conda-explicit.txt present in --out it is installed from that
# file; otherwise it is solved from env-spec.txt and the explicit package list is
# exported to <out>/conda-explicit.txt for the commit.
#
# Options: --out <dir>, --max-gib <n> (the harness memory preflight; 56, inside the
# 64 GiB heavy rows; 120 on heavylong), GF_RANKS (audit ranks, 16).
set -uo pipefail

usage() { sed -n '/^# run_v3_fleet.sh/,/^set -uo pipefail/p' "$0" | sed '$d;s/^# \{0,1\}//'; }
die() { echo "run_v3_fleet: $*" >&2; exit 1; }

HERE=$(cd "$(dirname "$0")" && pwd) || die "cannot locate this script"
ROOT=$(cd "$HERE/../../../.." && pwd) || die "cannot find the repository root"
DOCKER=$ROOT/reference/meep/docker
CFG=$DOCKER/matched_initial_2g4.json
V2=$DOCKER/matched_antenna_v2.py
V3=$DOCKER/matched_antenna_v3.py
DUMP=$ROOT/benchmarks/patch_antenna_conformal/geometry/rbD_L1_copper_38_sm45.json
REC=$ROOT/benchmarks/fdtd_density_baseline/meep_runs/v3
WORK=${EDA_JOB_DIR:-/var/tmp/repo-script-job}
MM=$WORK/micromamba
PREFIX=$WORK/meep-env
MM_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-linux-64
MM_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
MAX_GIB=56

OUT=$REC
STAGE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) [ $# -ge 2 ] || die "--out needs a directory"; OUT=$2; shift 2 ;;
    --max-gib) [ $# -ge 2 ] || die "--max-gib needs a number"; MAX_GIB=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) STAGE=$1; shift; break ;;
  esac
done
[ -n "$STAGE" ] || { usage >&2; exit 2; }
mkdir -p "$OUT/logs" || die "cannot create $OUT"
for f in "$CFG" "$V2" "$V3" "$DUMP"; do [ -f "$f" ] || die "missing $f"; done
START_UTC=$(date -u +%FT%TZ)

IMDS=http://169.254.169.254
TOK=$(curl -fsS -m 3 -X PUT "$IMDS/latest/api/token" -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' 2>/dev/null || true)
imds() { [ -n "$TOK" ] || return 0; curl -fsS -m 3 -H "X-aws-ec2-metadata-token: $TOK" "$IMDS/latest/$1" 2>/dev/null || true; }
GF_INSTANCE_ID="$(imds meta-data/instance-id)"; GF_INSTANCE_TYPE="$(imds meta-data/instance-type)"
GF_AZ="$(imds meta-data/placement/availability-zone)"; GF_AMI_ID="$(imds meta-data/ami-id)"
export GF_INSTANCE_ID GF_INSTANCE_TYPE GF_AZ GF_AMI_ID

install_env() { # the pinned Meep 1.34.0 environment, under the job directory
  mkdir -p "$MM/bin" "$MM/root/pkgs" || return 1
  curl -fsSL --retry 3 --max-time 300 -o "$MM/bin/micromamba" "$MM_URL" || { echo "micromamba download failed"; return 1; }
  echo "$MM_SHA256  $MM/bin/micromamba" | sha256sum -c - >/dev/null 2>&1 || { echo "micromamba sha256 mismatch"; return 1; }
  chmod +x "$MM/bin/micromamba"
  export MAMBA_ROOT_PREFIX="$MM/root"
  if [ -f "$OUT/conda-explicit.txt" ]; then
    export GF_ENV_SPEC=conda-explicit.txt
    "$MM/bin/micromamba" create -y -q -p "$PREFIX" --file "$OUT/conda-explicit.txt" || { echo "environment install failed"; return 1; }
  else
    export GF_ENV_SPEC=env-spec.txt
    "$MM/bin/micromamba" create -y -q -p "$PREFIX" --override-channels -c conda-forge --file "$HERE/env-spec.txt" \
      || { echo "environment solve failed"; return 1; }
    # @EXPLICIT form: micromamba's own `list --explicit` starts with a header line that
    # `create --file` would try to solve as a spec.
    { printf '# This file may be used to create an environment using:\n# $ micromamba create -p <prefix> --file <this file>\n@EXPLICIT\n'
      "$MM/bin/micromamba" list -p "$PREFIX" --explicit | grep '^https://'; } > "$OUT/conda-explicit.txt" \
      || { echo "explicit export failed"; return 1; }
  fi
  [ "$(grep -c '^https://' "$OUT/conda-explicit.txt")" -ge 100 ] || { echo "explicit package list is short"; return 1; }
  export PATH="$PREFIX/bin:$PATH" CONDA_PREFIX="$PREFIX"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
  python -c 'import sys, meep as mp; sys.exit(0 if mp.__version__ == "1.34.0" else 1)' \
    || { echo "Meep 1.34.0 is not importable"; return 1; }
}

tree_rss_kb() { # resident set (kB) of a process and all its descendants
  ps -eo pid=,ppid=,rss= | awk -v root="$1" '
    { p[$1] = $2; rss[$1] = $3; ids[NR] = $1 }
    END { m[root] = 1; change = 1
          while (change) { change = 0
            for (i = 1; i <= NR; i++) { id = ids[i]; if (!(id in m) && (p[id] in m)) { m[id] = 1; change = 1 } } }
          s = 0; for (id in m) s += rss[id]; print s }'
}

sampler() { # sampler <root pid> <log>: the tree's resident set every 10 s, then its sampled peak
  ( peak=0
    while kill -0 "$1" 2>/dev/null; do
      kb=$(tree_rss_kb "$1"); [ "${kb:-0}" -gt "$peak" ] && peak=$kb
      echo "$(date -u +%FT%TZ) rss_kb=$kb" >> "$2"; sleep 10
    done
    echo "sampled_peak_kb=$peak" >> "$2" ) &
}

solve() { # solve <name> <ranks> <harness> [args...]: record <name>.json, logs/<name>.*
  local name=$1 np=$2 harness=$3; shift 3
  local log="$OUT/logs/$name.log" pid rc
  date -u +%FT%TZ > "$OUT/logs/$name.start"
  mpirun -np "$np" python "$harness" "$@" --output "$OUT/$name.json" > "$log" 2>&1 &
  pid=$!
  sampler "$pid" "$OUT/logs/$name.tree_rss.log"
  wait "$pid"; rc=$?
  sleep 11
  echo "exit=$rc end=$(date -u +%FT%TZ)" > "$OUT/logs/$name.exit"
  echo "run_v3_fleet: $name exit=$rc $(tail -n 1 "$log")"
  return "$rc"
}

snapshot() { # snapshot <name>: where and under what this stage ran
  python3 - "$OUT/$1.host.json" "$1" "$MM_URL" "$MM_SHA256" "$START_UTC" <<'PY'
import datetime, json, os, platform, subprocess, sys

out, stage, mm_url, mm_sha, started = sys.argv[1:6]


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=120).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def read_lines(path):
    try:
        with open(path) as handle:
            return handle.read().splitlines()
    except OSError:
        return []


mpi_version = command('mpirun', '--version') or ''
cpu = next((line.split(':', 1)[1].strip() for line in read_lines('/proc/cpuinfo') if line.startswith('model name')), None)
mem_kb = next((int(line.split()[1]) for line in read_lines('/proc/meminfo') if line.startswith('MemTotal')), None)
os_release = dict(line.split('=', 1) for line in read_lines('/etc/os-release') if '=' in line)
try:
    with open('/etc/eda-batch-image.json') as handle:
        image = json.load(handle)
except (OSError, ValueError):
    image = None
try:
    with open(os.path.join(os.path.dirname(out), 'conda-explicit.txt')) as handle:
        packages = sum(line.startswith('https://') for line in handle)
except OSError:
    packages = None
doc = {
    'schema': 'geode-meep-fleet-host/1',
    'issue': 1428,
    'stage': stage,
    'job_kind': 'repo-script (2am#6381), image profile heavylong, Spot',
    'source_commit': os.environ.get('RS_SOURCE_COMMIT') or None,
    'source_tarball_sha256': os.environ.get('RS_SRC_SHA256') or None,
    'instance': {k: os.environ.get(v) or None for k, v in (
        ('id', 'GF_INSTANCE_ID'), ('type', 'GF_INSTANCE_TYPE'),
        ('availability_zone', 'GF_AZ'), ('ami_id', 'GF_AMI_ID'))},
    'image_manifest': image,
    'host': {'architecture': platform.machine(), 'cpu_model': cpu, 'vcpus': os.cpu_count(),
             'memory_bytes': mem_kb * 1024 if mem_kb else None, 'kernel': platform.release(),
             'os': os_release.get('PRETTY_NAME', '').strip('"') or None},
    'environment': {'micromamba_url': mm_url, 'micromamba_sha256': mm_sha,
                    'installed_from': os.environ.get('GF_ENV_SPEC'), 'explicit_packages': packages},
    'meep_version': command('python', '-c', 'import meep; print(meep.__version__)'),
    'mpi': mpi_version.splitlines()[0] if mpi_version else None,
    'python': platform.python_version(),
    'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
    'stage_started_utc': started,
    'stage_ended_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
}
with open(out, 'w') as handle:
    json.dump(doc, handle, indent=2)
    handle.write('\n')
PY
}

finish() { snapshot "$1"; echo "run_v3_fleet: stage $STAGE done, $(date -u +%FT%TZ)"; }

install_env || exit $?
echo "run_v3_fleet: stage $STAGE on $(hostname), $(getconf _NPROCESSORS_ONLN) vCPU, $(date -u +%FT%TZ)"

case "$STAGE" in
  audit)
    NP=${GF_RANKS:-16}
    A=(--config "$CFG" --outline "$DUMP" --resolution 2.5 --loss-model conductivity --max-estimated-gib "$MAX_GIB")
    solve audit_opt_bent_R2.5 "$NP" "$V3" "${A[@]}" --outline-geometry moved --port dump --audit-only || exit $?
    solve audit_base_bent_R2.5 "$NP" "$V3" "${A[@]}" --outline-geometry base --port config --audit-only || exit $?
    solve timing_opt_R2.5.np8 8 "$V3" "${A[@]}" --outline-geometry moved --port dump --stop-after-steps 150 || exit $?
    solve timing_opt_R2.5.np16 16 "$V3" "${A[@]}" --outline-geometry moved --port dump --stop-after-steps 150 || exit $?
    finish audit ;;
  parity)
    P=(--config "$CFG" --resolution 2.5 --after-source 10 --check-interval 20 --max-checks 1
       --loss-model conductivity --max-estimated-gib "$MAX_GIB")
    solve v2_base_short_R2.5 8 "$V2" "${P[@]}" --geometry bent & p1=$!
    solve v3_base_short_R2.5 8 "$V3" "${P[@]}" --outline "$DUMP" --outline-geometry base --port config & p2=$!
    rc=0
    wait "$p1" || rc=1
    wait "$p2" || rc=1
    [ "$rc" -eq 0 ] || exit "$rc"
    python3 - "$OUT" <<'PY' || exit $?
import json, sys

out = sys.argv[1]
a = json.load(open(f'{out}/v2_base_short_R2.5.json'))   # v2: matched_antenna_v2.py, --geometry bent
b = json.load(open(f'{out}/v3_base_short_R2.5.json'))   # v3: the dump's base outline, v2's port rule
REL_TOL = 1e-9


def diff(x, y, path=''):
    """Largest absolute and relative difference of two same-shaped structures."""
    if isinstance(x, dict):
        if not isinstance(y, dict) or x.keys() != y.keys():
            raise SystemExit(f'FAIL parity {path}: keys differ')
        pairs = [diff(x[k], y[k], f'{path}.{k}') for k in x]
    elif isinstance(x, list):
        if not isinstance(y, list) or len(x) != len(y):
            raise SystemExit(f'FAIL parity {path}: length differs')
        pairs = [diff(p, q, f'{path}[{i}]') for i, (p, q) in enumerate(zip(x, y))]
    else:
        d = abs(x - y)
        return d, d / max(abs(x), abs(y), 1e-300)
    return max(p[0] for p in pairs), max(p[1] for p in pairs)


layout_keys = sorted(a['layout'])
layout_bad = [k for k in layout_keys if a['layout'][k] != b['layout'].get(k)]
audit_keys = sorted(k for k in a['audit'] if k in b['audit'])
audit_bad = [k for k in audit_keys if a['audit'][k] != b['audit'][k]]
fields = {name: diff(a[name], b[name], name) for name in (
    'voltage_dft', 'injected_current_dft', 'snapshots', 'time_step', 'steps', 'geometry_objects',
    'discrete_port_ohm', 'n_source_samples', 'n_monitor_samples', 'estimated_cells')}
worst_abs = max(v[0] for v in fields.values())
worst_rel = max(v[1] for v in fields.values())
doc = {
    'schema': 'geode-meep-v3-parity/1',
    'geometry': 'initial, bent', 'resolution_cells_per_mm': 2.5, 'mpi_ranks_each': 8,
    'settings': {k: a[k] for k in ('after_source', 'check_interval', 'max_checks')},
    'snapshots_compared': len(a['snapshots']), 'meep_time': a['snapshots'][-1]['time'],
    'reference': {'record': 'v2_base_short_R2.5.json', 'harness_version': a['harness_version'],
                  'source_sha256': a['source_sha256']},
    'candidate': {'record': 'v3_base_short_R2.5.json', 'harness_version': b['harness_version'],
                  'source_sha256': b['source_sha256'], 'v2_source_sha256': b['v2_source_sha256']},
    'layout_keys': layout_keys, 'layout_keys_unequal': layout_bad,
    'audit_keys': audit_keys, 'audit_keys_unequal': audit_bad,
    'audit_errors': [a['audit']['errors'], b['audit']['errors']],
    'candidate_patch_columns_with_wrong_metal_rows': b['audit']['patch_columns_with_wrong_metal_rows'],
    'fields': {name: {'max_abs_diff': v[0], 'max_rel_diff': v[1]} for name, v in fields.items()},
    'max_abs_diff': worst_abs, 'max_rel_diff': worst_rel, 'tolerance_rel': REL_TOL,
    'pass': not layout_bad and not audit_bad and not any(a['audit']['errors'] + b['audit']['errors'])
            and b['audit']['patch_columns_with_wrong_metal_rows'] == 0 and worst_rel <= REL_TOL,
}
with open(f'{out}/parity_base_bent_R2.5.json', 'w') as handle:
    json.dump(doc, handle, indent=2)
    handle.write('\n')
print('V3_PARITY', 'pass' if doc['pass'] else 'FAIL', 'max_abs_diff', worst_abs, 'max_rel_diff', worst_rel)
sys.exit(0 if doc['pass'] else 1)
PY
    finish parity ;;
  run)
    [ $# -ge 3 ] || { usage >&2; exit 2; }
    tag=$1; res=$2; np=$3; shift 3
    solve "$tag" "$np" "$V3" --config "$CFG" --outline "$DUMP" --outline-geometry moved --port dump \
      --resolution "$res" --loss-model conductivity --max-estimated-gib "$MAX_GIB" "$@" || exit $?
    finish "$tag" ;;
  *) usage >&2; exit 2 ;;
esac
