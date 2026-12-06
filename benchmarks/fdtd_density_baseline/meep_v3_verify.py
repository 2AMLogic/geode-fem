#!/usr/bin/env python3
"""Validate the #1427 harness-v3 outline loader (``matched_antenna_v3.py``).

Standard library only; every check is an explicit ``raise`` so it stays active
under ``python -O``. No Meep run is involved: the loader/voxelizer is pure
Python, and the parity check compares it with the *committed* v2 records.

* v1 and v2 are untouched: SHA-256 of ``matched_antenna.py``,
  ``diag_antenna.py`` and ``matched_antenna_v2.py`` equal the pinned values.
* The optimized-geometry dump is the pinned file (SHA-256).
* Initial-geometry parity: the loader applied to the dump's ``base`` outline with
  v2's port rule reproduces, key by key, the ``layout`` of the committed v2
  records ``c_bent_R2.5``, ``c_bent_R5`` and ``c_flat_R2.5``: same columns, plane
  indices, metal rows, port, substrate, so Meep receives the same Yee-grid
  conductors and the same grid audit as in those runs. Every patch column has
  the same rows [ja, jb]. At its left boundary, Ey sees the union of both
  same-plane sheets (half-open row spans). Beyond the metal it sees FR-4
  beside a taller substrate on the left, or the open face otherwise.
* Optimized outline (``moved``, port from the dump): a golden digest of the
  layout at R2.5 and R5; an independent point-in-polygon rasterization of every
  patch column (rows ja + 1 .. jb - 1 inside the outline, rows ja - 1 and jb + 1
  outside; the columns next to the first and last are not wholly inside); the
  port rows lie strictly inside the port column's metal rows; the voxelized
  copper area is within 3 % of the outline area (R5).
* Loader edge cases raise: a U-shaped outline (non-contiguous metal), an outline
  that leaves the substrate, a feed outside the outline, an odd gap-cell
  count, a config that disagrees with the dump board.
* A perturbed outline vertex or a moved feed changes the layout.
* The records of the first live checks on the Spot batch fleet (``meep_runs/v3/``, #1428):
  their SHA256SUMS, the linux-64 environment the job solved, the job script as it ran,
  the optimized outline's audit as Meep ran it (it stops before stepping: the per-column
  Ey check reports the neighbouring column's sheet, every string reproduced by that rule),
  a v2/v3 pair on the initial geometry (identical fields), and the job envelopes.
"""
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCKER = ROOT / 'reference/meep/docker'
V2REC = HERE / 'meep_runs/v2'
DUMP = ROOT / 'benchmarks/patch_antenna_conformal/geometry/rbD_L1_copper_38_sm45.json'
PINS = {
    'matched_antenna.py': '66d3285f058b42a62bd26671bb9c2955fd66572de99f4c0a1d96f35f7d9d6d05',
    'diag_antenna.py': '6c77c54503ed6346c9a97e5f94735d8568d6c7afa51777f23ec1de7118bcf306',
    'matched_antenna_v2.py': 'af90734973f04325fa3e21119eaa259c44de9fdb2b350653c0add26190aeddbc',
}
DUMP_SHA256 = '1454c7c750dbc78ff6626b35754f4183d08bb163d45a0d259e19a21e7d38156c'
GOLDEN = {2.5: 'b504b739a3928cd23be26a31c2bb4b0e62d077561b1e3860cdfbfe808e0b9707',
          5: '751d8537e7426cd2480dec8912f3e6825b59566a0a345bdaef8e621b7cb6920b'}
PARITY = {'c_bent_R2.5': ('bent', 2.5), 'c_bent_R5': ('bent', 5), 'c_flat_R2.5': ('flat', 2.5)}


def check(cond, msg):
    if not cond:
        raise SystemExit(f'FAIL: {msg}')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def load_v3():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('matched_antenna_v3', DOCKER / 'matched_antenna_v3.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def digest(layout):
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def inside(poly, s, y):
    """Even-odd ray casting, written independently of the loader's scanline rule."""
    hit = False
    for (s0, y0), (s1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > y) != (y1 > y) and s < s0 + (y - y0) / (y1 - y0) * (s1 - s0):
            hit = not hit
    return hit


def area(poly):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2


def raises(fn, what):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise SystemExit(f'FAIL: no error for {what}')


# ------------------------------------------------------------------ fleet records (#1428)
# The first live checks of the Meep side, run as repo-script jobs on the Spot batch
# fleet (2am#6381) on x86_64 and committed under meep_runs/v3/.
V3REC = HERE / 'meep_runs/v3'
ARCHIVED_V3_SHA256 = '5cd627a7a40db5f1f2e2c4008d1343680b349fcb9cbb5744fa5987f0a399536c'
FLEET = 'fleet/rs-20261206T092606Z-e0aa72e6'      # heavy profile, Spot m7i.4xlarge
RUN_COMMIT = 'e0aa72e68adb297b67d060feac211ce5b287bd3a'   # the tree the jobs ran
RAN = 'sources/run_v3_fleet.e0aa72e6.sh'         # the job script as that commit had it
RAN_SHA256 = 'ae4b683c2eaa6e5812e0d593ef4cc283c431c36891919c46480e406e55e5410b'
MICROMAMBA_SHA256 = '701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd'
IMAGE_ID = 'ami-08688417b66e0c74d'
ENV_SPEC = ['python=3.11.17', 'pymeep=1.34.0=mpi_mpich_py311*_1', 'mpich=4.3.2', 'mpi4py=4.1.2',
            'h5py=3.16.0=mpi_mpich_*', 'hdf5=1.14.6=mpi_mpich_*', 'fftw=3.3.10=mpi_mpich_*',
            'libctl=4.7.1', 'numpy=2.4.6']
# Every direct pin of env-spec.txt, as the linux-64 solve realized it.
PINNED = ('python-3.11.17', 'pymeep-1.34.0-mpi_mpich_py311h19cc00f_1', 'mpich-4.3.2', 'mpi4py-4.1.2',
          'h5py-3.16.0-mpi_mpich', 'hdf5-1.14.6-mpi_mpich', 'fftw-3.3.10-mpi_mpich', 'libctl-4.7.1', 'numpy-2.4.6')
# The live audit on the optimized outline at R2.5: the columns whose Ey string it reported,
# the columns the harness counts as wrong (those 14 and 8 beside a downward staircase step).
EY_COLUMNS = [-43, -36, -19, 47, 49, 50, 51, 52, 54, 55, 56, 58, 59, 60]
EY_DOWNSTEPS = 8
EY_FLAGGED = 22
# The parity pair: on the rectangle no column gains rows from its neighbour, so the audit's
# count there is the 4 columns beside a downward staircase step alone.
PARITY_DOWNSTEPS = 4
PARITY_FIELDS = ('voltage_dft', 'injected_current_dft', 'snapshots', 'time_step', 'steps')


def ey_string(i, rows, planes, own_only=False):
    """Ey metal at the left boundary of column i, rows ja-2 .. jb+1 (the audit's own scan).

    A run's sheet spans x from i0*dx - e to i1*dx + e and Ey is sampled on the column
    boundaries, so the Ey samples at x = i*dx lie on column i's sheet and, when the left
    neighbour is on the same plane, on that neighbour's sheet too: Meep reports the union.
    """
    metal = set(range(rows[i][0], rows[i][1]))
    if not own_only and i - 1 in rows and planes[i - 1] == planes[i]:
        metal |= set(range(rows[i - 1][0], rows[i - 1][1]))
    return ''.join('M' if j in metal else 'I' for j in range(rows[i][0] - 2, rows[i][1] + 2))


def fleet_environment():
    """The pinned linux-64 environment the jobs solved, and the job script as it ran."""
    lines = (V3REC / 'conda-explicit.txt').read_text().splitlines()
    urls = [l for l in lines if l.startswith('https://')]
    check(all(not l.strip() or l.startswith(('https://', '#', '@EXPLICIT', 'List of packages in environment:'))
              for l in lines), 'fleet environment: a line that is not a package URL')
    check(all(re.fullmatch(r'https://conda\.anaconda\.org/conda-forge/(linux-64|noarch)/\S+\.(conda|tar\.bz2)', u)
              for u in urls),
          'fleet environment: a package outside conda-forge linux-64/noarch')
    check(len(urls) >= 100 and sum('/pymeep-1.34.0-' in u for u in urls) == 1, 'fleet environment: Meep 1.34.0 count')
    check(all(any(p in u for u in urls) for p in PINNED), 'fleet environment: a pin of env-spec.txt was not realized')
    check((V3REC / 'env-spec.txt').read_text().split() == ENV_SPEC, 'fleet environment: env-spec.txt changed')
    raw = [sorted(l for l in (V3REC / FLEET / shard / 'conda-explicit.txt').read_text().splitlines()
                  if l.startswith('https://')) for shard in ('s00', 's01')]
    check(raw[0] == raw[1] == sorted(urls), 'fleet environment: the shards solved different packages')
    check(sha(V3REC / RAN) == RAN_SHA256, 'fleet environment: the job script as run')
    check(f'MM_SHA256={MICROMAMBA_SHA256}' in (V3REC / RAN).read_text(), 'fleet environment: micromamba pin')
    check(sha(V3REC / 'sources/matched_antenna_v3.5cd627a7a40d.py') == ARCHIVED_V3_SHA256
          and sha(V3REC / 'sources/matched_antenna_v2.af90734973f0.py') == PINS['matched_antenna_v2.py'],
          'fleet environment: the archived harness sources')


def fleet_audit():
    """The optimized outline's audit stops before stepping: 14 Ey strings, all the boundary rule."""
    run = load(V3REC / 'audit_opt_bent_R2.5.json'); a = run['audit']; L = run['layout']
    check(run['schema'] == 'geode-matched-meep/3' and run['harness_version'] == 'matched-antenna/3'
          and run['source_sha256'] == ARCHIVED_V3_SHA256 and run['v2_source_sha256'] == PINS['matched_antenna_v2.py'],
          'fleet audit: provenance')
    check(run['meep_version'] == '1.34.0' and run['architecture'] == 'x86_64' and run['mode'] == 'antenna'
          and run['geometry'] == 'bent' and run['resolution_cells_per_mm'] == 2.5
          and run['fr4_model']['model'] == 'conductivity', 'fleet audit: spec')
    check(digest(L) == GOLDEN[2.5], 'fleet audit: the layout Meep audited is not the golden R2.5 one')
    o = L['outline']
    check(o['which'] == 'moved' and o['port'] == 'dump' and o['dump_sha256'] == DUMP_SHA256 and o['dump'] == DUMP.name,
          'fleet audit: outline')
    errors = a['errors']
    check(run['aborted_before_stepping'] is True and errors
          and all(e.startswith('patch Ey rows of column ') for e in errors),
          'fleet audit: an error outside the per-column Ey extent check')
    reported = {int(e[len('patch Ey rows of column '):].split(':', 1)[0]): e.split(': ', 1)[1] for e in errors}
    rows = {i: (lo, hi) for i, lo, hi in L['patch_column_rows']}; planes = dict(L['patch_columns'])
    flagged = sorted(i for i in rows if ey_string(i, rows, planes) != ey_string(i, rows, planes, own_only=True))
    counted = sorted(i for i in rows if ey_string(i, rows, planes).count('M') != rows[i][1] - rows[i][0])
    check(sorted(reported) == EY_COLUMNS == counted, 'fleet audit: the reported columns are not those whose Ey count differs')
    # The harness also counts a column whose Ey rows differ from its own without a change of
    # count and says nothing about it: the 8 columns just right of a downward staircase step,
    # where the taller left column's FR-4 block reaches e past the boundary, so Ey on the open
    # face beyond the patch reads FR-4 and not the face. Inferred from the box extents; the
    # count is the record's.
    down = [i for i in rows if i - 1 in rows and planes[i - 1] == planes[i] + 1]
    check(len(flagged) + len(down) == a['patch_columns_with_wrong_metal_rows'] == EY_FLAGGED
          and len(down) == EY_DOWNSTEPS, 'fleet audit: flagged-column count')
    check(all(ey_string(i, rows, planes) == text for i, text in reported.items()),
          'fleet audit: an Ey string the column-boundary rule does not reproduce')
    n, w = L['n_gap'], L['n_port_rows']
    check(a['patch_columns'] == len(rows) == 123 and a['ex_columns_with_n_gap'] == 123, 'fleet audit: Ex gap under every column')
    check(a['ez_step_lines'] == 16 and a['ez_lines'] == 122 and a['ez_free_run_histogram'] == {'3': 16, '4': 106},
          'fleet audit: interior Ez lines and staircase steps')
    conv = a['lattice_convention']
    check(all(conv[c]['assumed_pure'] and conv[c]['shifted_has_mixed'] for c in ('Ex', 'Ey', 'Ez'))
          and all('?' not in conv[c]['assumed'] for c in ('Ex_axis0', 'Ey_axis1', 'Ez_axis0'))
          and all('?' in conv[c]['shifted'] for c in ('Ex_axis0', 'Ey_axis1')), 'fleet audit: lattice conventions')
    port = a['port']
    check(port['ez'] == 'F' * (w * n) and port['ey_inner'] == 'F' * ((w - 1) * (n - 1))
          and all(set(port[k]) == {'F'} for k in ('ez_rows_outside', 'ez_lines_beside', 'ey_outer'))
          and abs(a['port_discrete_ohm'] - 50) < 1e-9 and abs(run['discrete_port_ohm'] - 50) < 1e-9,
          'fleet audit: port')
    check((V3REC / 'logs/audit_opt_bent_R2.5.exit').read_text().startswith('exit=1 ')
          and 'grid audit failed' in (V3REC / 'logs/audit_opt_bent_R2.5.log').read_text(), 'fleet audit: log')


def fleet_parity():
    """v2 and v3 give the same initial-geometry fields; the stage's own exit is the audit's false alarm."""
    p = load(V3REC / 'parity_base_bent_R2.5.json')
    a = load(V3REC / 'v2_base_short_R2.5.json'); b = load(V3REC / 'v3_base_short_R2.5.json')
    for r, want in ((a, PINS['matched_antenna_v2.py']), (b, ARCHIVED_V3_SHA256)):
        check(r['source_sha256'] == want and r['meep_version'] == '1.34.0' and r['architecture'] == 'x86_64'
              and r['mode'] == 'antenna' and r['mpi_ranks'] == 8 and r['audit']['errors'] == [], 'fleet parity: provenance')
    v2 = load(V2REC / 'c_bent_R2.5.json')
    check(a['layout'] == v2['layout'] and a['audit'] == load(V2REC / 'audit_bent_R2.5.json')['audit'],
          'fleet parity: v2 here against the committed v2 record (Graviton, 4 ranks)')
    # v3's layout is v2's plus the row table and the outline record.
    check(b['schema'] == 'geode-matched-meep/3' and b['v2_source_sha256'] == PINS['matched_antenna_v2.py']
          and set(b['layout']) == set(a['layout']) | {'patch_column_rows', 'outline'}
          and all(b['layout'][k] == v for k, v in a['layout'].items())
          and b['layout']['outline']['which'] == 'base' and b['layout']['outline']['port'] == 'config',
          'fleet parity: v3 layout')
    slices = {'slice_Ex', 'slice_Ez'}      # the two audit functions record these differently
    check(all(b['audit'][k] == v for k, v in a['audit'].items() if k in b['audit'] and k not in slices),
          'fleet parity: audit')
    rows = {i: (lo, hi) for i, lo, hi in b['layout']['patch_column_rows']}; planes = dict(b['layout']['patch_columns'])
    down = [i for i in rows if i - 1 in rows and planes[i - 1] == planes[i] + 1]
    check(not [i for i in rows if ey_string(i, rows, planes) != ey_string(i, rows, planes, own_only=True)]
          and len(down) == b['audit']['patch_columns_with_wrong_metal_rows'] == PARITY_DOWNSTEPS,
          'fleet parity: the columns the audit flags on the rectangle')
    check(all(a[name] == b[name] for name in PARITY_FIELDS) and p['max_abs_diff'] == p['max_rel_diff'] == 0.0,
          'fleet parity: v2 and v3 fields')
    check(p['pass'] is False and p['layout_keys_unequal'] == [] and sorted(p['audit_keys_unequal']) == sorted(slices)
          and p['candidate_patch_columns_with_wrong_metal_rows'] == PARITY_DOWNSTEPS
          and len(a['snapshots']) == p['snapshots_compared'] == 2
          and p['meep_time'] == a['snapshots'][-1]['time'], 'fleet parity: the stage record')
    for name in ('v2_base_short_R2.5', 'v3_base_short_R2.5'):
        check((V3REC / f'logs/{name}.exit').read_text().startswith('exit=0 '), f'fleet parity: {name} exit')


def fleet_envelopes():
    """Both shards ran as real Spot jobs of one group on the heavy image."""
    for shard, code in (('s00', 1), ('s01', 1)):
        run = load(V3REC / FLEET / shard / 'run.json'); status = load(V3REC / FLEET / shard / 'status.json')
        check(run['kind'] == 'repo-script' and run['repo'] == '2AMLogic/geode-fem' and run['commit'] == RUN_COMMIT
              and run['exit_code'] == code and run['image_id'] == IMAGE_ID
              and run['instance_type'] == status['instance_type'] and status['ami_id'] == IMAGE_ID
              and status['lifecycle'] == 'spot' and status['spot'] is True, f'fleet envelope {shard}')


def fleet_checksums():
    listed = {}
    for line in (V3REC / 'SHA256SUMS').read_text().splitlines():
        want, rel = line.split('  ', 1)
        listed[rel] = want
    files = sorted(str(p.relative_to(V3REC)) for p in V3REC.rglob('*')
                   if p.is_file() and p != V3REC / 'SHA256SUMS')
    check(sorted(listed) == files, 'fleet records: SHA256SUMS does not list exactly the committed files')
    check(all(sha(V3REC / rel) == want for rel, want in listed.items()), 'fleet records: SHA256SUMS mismatch')


def fleet_records():
    fleet_checksums()
    fleet_environment()
    fleet_audit()
    fleet_parity()
    fleet_envelopes()


def main():
    for name, want in PINS.items():
        check(sha(DOCKER / name) == want, f'{name} changed (v1/v2 must stay byte-identical)')
    check(sha(DUMP) == DUMP_SHA256, 'optimized-geometry dump differs from the pinned file')
    v3 = load_v3()
    cfg = json.loads((DOCKER / 'matched_initial_2g4.json').read_text())
    base, moved = v3.load_outline(DUMP, 'base'), v3.load_outline(DUMP, 'moved')
    check(base['dump_sha256'] == DUMP_SHA256, 'loader hash')

    # 1. Initial-geometry parity with the committed v2 records.
    for name, (geo, res) in PARITY.items():
        rec = json.loads((V2REC / f'{name}.json').read_text())['layout']
        got = json.loads(json.dumps(v3.layout3(cfg, res, geo, base, 'config')))
        for key, value in rec.items():
            check(got.get(key) == value, f'parity {name}: layout[{key!r}] differs from the v2 record')
        rows = {tuple(r[1:]) for r in got['patch_column_rows']}
        check(rows == {tuple(rec['patch_rows'])}, f'parity {name}: patch columns do not all span {rec["patch_rows"]}')
        check(len(got['patch_column_rows']) == len(rec['patch_columns']), f'parity {name}: column count')

    # 2. Optimized outline.
    for res, golden in GOLDEN.items():
        L = v3.layout3(cfg, res, 'bent', moved, 'dump')
        check(digest(L) == golden, f'R{res}: optimized-outline layout differs from the golden digest')
        dx, yc = L['dx'], L['board_centre_mm'][1]
        xc = L['board_centre_mm'][0]; R = L['bend_radius_mm']
        poly = moved['polygon']
        rows = {i: (a, b) for i, a, b in L['patch_column_rows']}
        idx = sorted(rows)
        check(idx == list(range(idx[0], idx[-1] + 1)), f'R{res}: patch columns not contiguous')
        check(len(rows) == len(L['patch_columns']), f'R{res}: row table and column list differ')
        chart = lambda i: R * math.asin(((i + 0.5) * dx - xc) / R)  # noqa: E731
        for i in idx:
            ja, jb = rows[i]; c = chart(i)
            check(all(inside(poly, c, j * dx - yc) for j in range(ja + 1, jb)), f'R{res}: column {i} metal outside the outline')
            edge = (c - dx / 2 + 1e-7, c, c + dx / 2 - 1e-7)  # tightest of the column's scanlines binds
            check(not all(inside(poly, s, (ja - 1) * dx - yc) for s in edge)
                  and not all(inside(poly, s, (jb + 1) * dx - yc) for s in edge),
                  f'R{res}: column {i} stops short of the outline')
        for i in (idx[0] - 1, idx[-1] + 1):  # neighbours must not be wholly inside
            c = chart(i)
            whole_inside = all(inside(poly, c + o, y) for o in (-dx / 2 + 1e-7, 0, dx / 2 - 1e-7)
                               for y in (0.0,))
            check(not whole_inside, f'R{res}: column {i} next to the patch is wholly inside the outline')
        ip = L['port_line_i']; j0, j1 = L['port_rows']
        check(rows[ip][0] < j0 and j1 < rows[ip][1], f'R{res}: port outside the metal rows of its column')
        check(L['n_port_rows'] == j1 - j0 + 1, f'R{res}: port row count')
        check(abs(L['port_centre_mm'][1] - (moved['feed_y'] + yc)) <= 0.5 * dx + 1e-9, f'R{res}: feed y snapped too far')
        if res == 5:
            vox = sum((b - a) for _, a, b in L['patch_column_rows']) * dx * dx
            check(abs(vox / area(poly) - 1) < 0.03, f'R5: voxelized area {vox:.1f} vs outline {area(poly):.1f} mm^2')

    # 3. Edge cases.
    sq = lambda w, h: [(-w, -h), (w, -h), (w, h), (-w, h)]  # noqa: E731
    def with_poly(poly, **kw):
        o = copy.deepcopy(base); o['polygon'] = poly; o.update(kw); return o
    u_shape = [(-19, -14), (19, -14), (19, -2), (5, -2), (5, 2), (19, 2), (19, 14), (-19, 14)]  # slot cut in from +s
    raises(lambda: v3.layout3(cfg, 2.5, 'bent', with_poly(u_shape), 'config'), 'non-contiguous (U-shaped) outline')
    raises(lambda: v3.layout3(cfg, 2.5, 'bent', with_poly(sq(40, 14)), 'config'), 'outline beyond the substrate')
    raises(lambda: v3.layout3(cfg, 2.5, 'bent', with_poly(sq(19, 14), feed_y=20.0), 'dump'), 'feed outside the outline')
    odd = copy.deepcopy(cfg); odd['patch']['h'] = 1.5
    raises(lambda: v3.layout3(odd, 2, 'bent', with_poly(base['polygon'], nominal=dict(base['nominal'], h=1.5)), 'dump'),
           'odd gap-cell count (1.5 mm at R2 = 3 cells)')
    bad = copy.deepcopy(cfg); bad['patch']['patch_w'] = 37.0
    raises(lambda: v3.layout3(bad, 2.5, 'bent', base, 'config'), 'config board differing from the dump')
    off = [(s + 0.013, y - 0.007) for s, y in base['polygon']]  # off-lattice vertices still snap, like v2
    L = v3.layout3(cfg, 2.5, 'bent', with_poly(off), 'config')
    check(L['patch_rows'] in ([-36, 36], [-37, 35], [-36, 35], [-37, 36]), 'off-lattice outline snapped wrongly')

    # 4. The loader reacts to outline and feed changes.
    ref = digest(v3.layout3(cfg, 2.5, 'bent', moved, 'dump'))
    pert = copy.deepcopy(moved)
    k = max(range(len(pert['polygon'])), key=lambda n: pert['polygon'][n][0])
    pert['polygon'][k] = (pert['polygon'][k][0] + 1.0, pert['polygon'][k][1])
    try:
        changed = digest(v3.layout3(cfg, 2.5, 'bent', pert, 'dump')) != ref
    except ValueError:
        changed = True  # the loader refused the degenerate outline
    check(changed, 'a perturbed outline vertex went unnoticed')
    fed = copy.deepcopy(moved); fed['feed_y'] -= 2.0
    check(digest(v3.layout3(cfg, 2.5, 'bent', fed, 'dump')) != ref, 'a moved feed went unnoticed')

    # 5. The live checks of the Meep side on the Spot batch fleet, committed under meep_runs/v3/.
    fleet_records()
    print('meep_v3_verify: OK (parity with v2 R2.5/R5/flat layouts; optimized outline R2.5, R5; fleet records)')


if __name__ == '__main__':
    main()
