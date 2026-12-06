#!/usr/bin/env python3
"""Mutation tests for meep_v3_verify.py (#1427, #1428). Each case must make the verifier fail.

Each case copies the verifier inputs to a temporary directory and changes a
harness, geometry dump, parity record or fleet artifact. Fleet cases can also
regenerate the checksums to exercise the verifier's content checks.

The default suite uses the standard library. Pass --live with a Meep-enabled
Python to also mutate the constructed sheets and riser and sample them with
the real grid audit. Exit status 0 means every mutation was caught.

    python3 benchmarks/fdtd_density_baseline/meep_v3_mutation_test.py
"""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
SRC = Path(__file__).resolve().parents[2]
WORK = Path(tempfile.mkdtemp(prefix='meep-v3-mutation-')) / 'repo'
PATHS = ['benchmarks/fdtd_density_baseline', 'benchmarks/patch_antenna_conformal/geometry',
         'reference/meep/docker']
V3 = 'reference/meep/docker/matched_antenna_v3.py'
VER = 'benchmarks/fdtd_density_baseline/meep_v3_verify.py'
GEOM = 'benchmarks/patch_antenna_conformal/geometry/rbD_L1_copper_38_sm45.json'
REC = 'benchmarks/fdtd_density_baseline/meep_runs/v2/c_bent_R2.5.json'
V3R = 'benchmarks/fdtd_density_baseline/meep_runs/v3'
AUDIT = f'{V3R}/audit_opt_bent_R2.5.json'
EXPLICIT = f'{V3R}/conda-explicit.txt'
PARITY = f'{V3R}/parity_base_bent_R2.5.json'
ENVELOPE = f'{V3R}/fleet/rs-20261206T092606Z-e0aa72e6'


def tracked():
    out = subprocess.run(['git', '-C', str(SRC), 'ls-files', '-z', '--', *PATHS],
                         capture_output=True, check=True).stdout.decode().split('\0')
    files = [f for f in out if f]
    assert files, 'git ls-files returned nothing'
    return files


TRACKED = tracked()


def fresh():
    if WORK.exists(): shutil.rmtree(WORK)
    for f in TRACKED:
        d = WORK / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / f, d)


def jedit(rel, fn):
    p = WORK / rel; d = json.loads(p.read_text()); fn(d); p.write_text(json.dumps(d, indent=2) + '\n')


def sub(rel, old, new):
    p = WORK / rel; t = p.read_text(); assert t.count(old) == 1, (rel, old); p.write_text(t.replace(old, new))


def edit_text(rel, fn):
    p = WORK / rel; p.write_text(fn(p.read_text()))


def resum():  # forge the checksums too, so the verifier's own reading of the record has to catch it
    d = WORK / V3R
    lines = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(d).as_posix()}'
             for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS']
    (d / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


def move_vertex(d):
    n = d['patch_outline_loop'][5]
    d['moved'][n][0] += 0.5


CASES = {
 'loader: metal rows floored instead of rounded': lambda: sub(V3, 'lo, hi = int(round((iv[0] + yc) / dx)), int(round((iv[1] + yc) / dx))',
                                                             'lo, hi = int(math.floor((iv[0] + yc) / dx)), int(math.floor((iv[1] + yc) / dx))'),
 'loader: feed y negated': lambda: sub(V3, "target = outline['feed_y'] + yc", "target = -outline['feed_y'] + yc"),
 'loader: feed s and y swapped': lambda: sub(V3, 'feed_s=float(feed[0]), feed_y=float(feed[1])', 'feed_s=float(feed[1]), feed_y=float(feed[0])'),
 'loader: bend axis z offset ignored': lambda: sub(V3, 'nodes[n][2] - z_axis', 'nodes[n][2]'),
 'loader: moved outline read from base': lambda: sub(V3, 'nodes, loop = d[which], d', 'nodes, loop = d["base"], d'),
 'loader: column test on the centre scanline only': lambda: sub(V3, 'for s in (c - dx / 2 + SCAN_INSET_MM, c, c + dx / 2 - SCAN_INSET_MM):', 'for s in (c,):'),
 'loader: contiguity check removed': lambda: sub(V3, 'if len(ys) != 2:', 'if False:'),
 'loader: substrate guard removed': lambda: sub(V3, "raise ValueError('the outline extends beyond the substrate board')", 'pass'),
 'loader: port-inside-outline guard removed': lambda: sub(V3, 'if not (ra < j0 and j0 + n_w - 1 < rb):', 'if False:'),
 'loader: odd-gap guard removed': lambda: sub(V3, 'if n_gap % 2:', 'if False:'),
 'loader: dump/config board mismatch ignored': lambda: sub(V3, "if abs(nom[key] - p[key]) > 1e-9:", 'if False:'),
 'loader: board centre offset dropped from the rows': lambda: sub(V3, '(iv[0] + yc) / dx', 'iv[0] / dx'),
 'dump: one outline vertex moved 0.5 mm': lambda: jedit(GEOM, move_vertex),
 'dump: moved feed y shifted': lambda: jedit(GEOM, lambda d: d['feed_moved_s_y_mm'].__setitem__(1, d['feed_moved_s_y_mm'][1] + 1.0)),
 'v2 harness edited': lambda: (WORK / 'reference/meep/docker/matched_antenna_v2.py').open('a').write('# edit\n'),
 'v1 harness edited': lambda: (WORK / 'reference/meep/docker/matched_antenna.py').open('a').write('# edit\n'),
 'v2 record layout edited (parity reference)': lambda: jedit(REC, lambda d: d['layout'].__setitem__('patch_rows', [-35, 36])),
 'v2 record port moved (parity reference)': lambda: jedit(REC, lambda d: d['layout'].__setitem__('port_rows', [18, 21])),
 'fleet audit: one reported Ey string edited': lambda: jedit(AUDIT, lambda d: d['audit']['errors'].__setitem__(
     0, d['audit']['errors'][0].replace(': I', ': M', 1))),
 'fleet audit: one reported Ey string dropped': lambda: jedit(AUDIT, lambda d: d['audit']['errors'].pop()),
 'fleet audit: an error of another kind added': lambda: jedit(AUDIT, lambda d: d['audit']['errors'].append('Ex column 0: AAM')),
 'fleet audit: flagged-column count edited': lambda: jedit(AUDIT, lambda d: d['audit'].__setitem__(
     'patch_columns_with_wrong_metal_rows', 14)),
 'fleet audit: row table edited': lambda: jedit(AUDIT, lambda d: d['layout']['patch_column_rows'][0].__setitem__(
     2, d['layout']['patch_column_rows'][0][2] + 1)),
 'fleet audit: record stamped with another v3 hash': lambda: jedit(AUDIT, lambda d: d.__setitem__('source_sha256', '0' * 64)),
 'fleet audit: record stamped with another Meep': lambda: jedit(AUDIT, lambda d: d.__setitem__('meep_version', '1.33.0')),
 'fleet audit: run recorded as not aborted': lambda: jedit(AUDIT, lambda d: d.__setitem__('aborted_before_stepping', False)),
 'fleet audit: exit log edited': lambda: edit_text(f'{V3R}/logs/audit_opt_bent_R2.5.exit', lambda t: t.replace('exit=1', 'exit=0')),
 'fleet parity: stage recorded as passed': lambda: jedit(PARITY, lambda d: d.__setitem__('pass', True)),
 'fleet parity: a v3 DFT value perturbed': lambda: jedit(f'{V3R}/v3_base_short_R2.5.json', lambda d: d['voltage_dft'][0].__setitem__(
     0, d['voltage_dft'][0][0] + 1e-12)),
 'fleet parity: flagged-column count on the rectangle edited': lambda: jedit(f'{V3R}/v3_base_short_R2.5.json', lambda d: d['audit'].__setitem__(
     'patch_columns_with_wrong_metal_rows', 0)),
 'fleet parity: v2 audit edited against the committed record': lambda: jedit(f'{V3R}/v2_base_short_R2.5.json',
                                                                             lambda d: d['audit'].__setitem__('ez_step_lines', 7)),
 'fleet parity: v3 record stamped with another v2 hash': lambda: jedit(f'{V3R}/v3_base_short_R2.5.json',
                                                                       lambda d: d.__setitem__('v2_source_sha256', '0' * 64)),
 'environment: a second shard recorded as solving other packages': lambda: edit_text(
     f'{ENVELOPE}/s01/conda-explicit.txt', lambda t: t.replace('linux-64/mpich-4.3.2', 'linux-64/mpich-4.3.1')),
 'environment: another Meep build in the explicit list': lambda: sub(
     EXPLICIT, 'pymeep-1.34.0-mpi_mpich_py311h19cc00f_1', 'pymeep-1.33.0-mpi_mpich_py311h19cc00f_1'),
 'environment: an aarch64 package in the explicit list': lambda: sub(
     EXPLICIT, 'conda-forge/linux-64/pymeep-1.34.0', 'conda-forge/linux-aarch64/pymeep-1.34.0'),
 'environment: a pin loosened in env-spec.txt': lambda: sub(f'{V3R}/env-spec.txt', 'mpich=4.3.2', 'mpich'),
 'environment: the archived v3 source edited': lambda: edit_text(f'{V3R}/sources/matched_antenna_v3.5cd627a7a40d.py', lambda t: t + '# edit\n'),
 'environment: the job script as run edited': lambda: edit_text(f'{V3R}/sources/run_v3_fleet.e0aa72e6.sh', lambda t: t + '# edit\n'),
 'checksums: one file dropped from SHA256SUMS': lambda: edit_text(f'{V3R}/SHA256SUMS', lambda t: '\n'.join(t.splitlines()[:-1]) + '\n'),
 'checksums: one hash altered': lambda: edit_text(f'{V3R}/SHA256SUMS', lambda t: t.replace(t.split('  ', 1)[0], '0' * 64, 1)),
 'envelope: the parity shard recorded as passing': lambda: jedit(f'{ENVELOPE}/s01/run.json', lambda d: d.__setitem__('exit_code', 0)),
}


def live_sheet_mutations():
    # At i=-43 the left sheet supplies the outermost row of the shared edge.
    sheet = '        z = (k + offset) * dx'
    cases = [
        ('unmutated', None, None, None),
        ('one row short', sheet, '        ja += (i1 == -43)\n' + sheet, 'patch Ey rows of column -43 '),
        ('one row long', sheet, '        ja -= (i1 == -43)\n' + sheet, 'patch Ey rows of column -43 '),
        ('missing riser', 'if a[2] == b[2]:', 'if a[2] == b[2] or a[1] == 16:', 'Ez step line 16:'),
    ]
    for name, old, new, diagnostic in cases:
        fresh()
        if old:
            sub(V3, old, new)
        # Keep the headline layout and remove unused air/PML in whole Yee cells.
        config = WORK / 'reference/meep/docker/matched_initial_2g4.json'
        data = json.loads(config.read_text())
        data['domain'].update(air_margin=8.0, pml_thick=1.0)
        config.write_text(json.dumps(data))
        record = WORK / 'audit.json'
        run = subprocess.run([sys.executable, str(WORK / V3), '--config', str(config),
                              '--outline', str(WORK / GEOM), '--resolution', '2.5',
                              '--loss-model', 'conductivity', '--audit-only', '--output', str(record)],
                             capture_output=True, text=True)
        if not record.is_file():
            raise RuntimeError(f'{name}: missing audit record\n{run.stderr}')
        audit = json.loads(record.read_text())['audit']
        if diagnostic is None:
            ok = run.returncode == 0 and not audit['errors'] and audit['patch_columns_with_wrong_metal_rows'] == 0
        else:
            ok = run.returncode == 1 and any(msg.startswith(diagnostic) for msg in audit['errors'])
        if not ok:
            raise RuntimeError(f"{name}: exit {run.returncode}, audit errors {audit['errors']}")
        print(f"live {name}: {diagnostic or 'clean audit'}")



FORGED = [k for k in CASES if k.startswith(('fleet audit:', 'envelope:', 'environment: another', 'environment: an aarch64',
                                              'environment: a pin', 'environment: the archived', 'fleet parity:',
                                              'environment: a second shard'))]
def forged(f):
    return lambda: (f(), resum())


for _k in FORGED:
    CASES[_k + ' (sums regenerated)'] = forged(CASES.pop(_k))

fresh()
base = subprocess.run([sys.executable, '-I', str(WORK / VER)], capture_output=True, text=True)
print('unmutated:', 'PASS' if base.returncode == 0 else 'FAIL ' + (base.stderr or base.stdout)[-300:])
bad = base.returncode != 0
for name, mutate in CASES.items():
    fresh(); mutate()
    r = subprocess.run([sys.executable, '-I', str(WORK / VER)], capture_output=True, text=True)
    caught = r.returncode != 0
    msg = (r.stderr.strip() or r.stdout.strip()).splitlines()[-1] if (r.stderr.strip() or r.stdout.strip()) else 'passed'
    print(f"{'CAUGHT' if caught else 'MISSED'}  {name}: {msg}")
    bad |= not caught
if '--live' in sys.argv:
    live_sheet_mutations()
shutil.rmtree(WORK.parent)
sys.exit(1 if bad else 0)
