#!/usr/bin/env python3
"""One physical model of the IHP SG13G2 inductor for both solvers (issue #2096).

    model.py LAYOUT.json OUTDIR LEVEL

LAYOUT.json is `scripts/gds2geode-layout.py` output for the pinned GDS with
`layermap.json`. Writes into OUTDIR: `mesh.msh` (MSH 4.1, GEODE),
`mesh22.msh` (the same mesh as MSH 2.2, Palace), `geode_p1.json`,
`geode_p2.json`, `palace_p1.json`, `palace_p2.json` and `mesh_info.json`.
Needs the Gmsh Python API (the SDK's `lib/` on PYTHONPATH).

Every physical input is declared here and nowhere else, so the two solver
configs cannot drift apart. Lengths are in um. Layer z positions, material
values and the two port definitions restate facts of the upstream example
(see README, "Provenance"); no upstream code is used.
"""
import hashlib
import json
import sys
from pathlib import Path

import gmsh

# Substrate surface above the wafer back side (substrate 180 + EPI 3.75).
Z0 = 183.75
# Dielectric slabs, bottom to top: name, thickness, eps_r, sigma [S/m].
STACK = [
    ("substrate", 180.0, 11.9, 2.0),
    ("epi", 3.75, 11.9, 5.0),
    ("oxide", 15.7303, 4.1, 0.0),
    ("passivation", 0.4, 6.6, 0.0),
    ("air", 200.0, 1.0, 0.0),
]
# Conductor layers: z_bottom and z_top above the substrate surface, sigma [S/m].
METALS = {
    "Metal1": (1.04, 1.46, 2.164e7),
    "TopMetal1": (6.4303, 8.4303, 2.78e7),
    "TopVia2": (8.4303, 11.2303, 3.143e6),
    "TopMetal2": (11.2303, 14.2303, 3.03e7),
}
# The GDS port marks: zero-width boxes on layers 201 / 202 at the lead ends,
# (x0, x1, y). Each is a vertical port from Metal1's top to TopMetal2's bottom.
PORTS = [(31.035, 36.435, -42.0), (51.565, 56.965, -42.0)]
PORT_R = 50.0
MARGIN = 50.0
# Common frequency grid [GHz].
FREQS = [1, 2, 3, 4, 5, 7, 10, 13, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60]
# Mesh levels: (size on conductors and ports, far-field size), um.
LEVELS = {"L0": (12.0, 80.0), "L1": (6.0, 50.0), "L2": (4.0, 40.0), "L3": (2.7, 30.0), "L4": (1.8, 25.0)}


def plane(polygon, z):
    """An OCC plane surface (with holes) for one layout polygon."""
    occ = gmsh.model.occ
    loops = []
    for ring in [polygon["outer"]] + polygon.get("holes", []):
        pts = [occ.addPoint(x, y, z) for x, y in ring]
        lines = [occ.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]
        loops.append(occ.addCurveLoop(lines))
    return occ.addPlaneSurface(loops)


def build(layout, out, level):
    h_c, h_max = LEVELS[level]
    occ = gmsh.model.occ
    conductors = {c["name"]: c["polygons"] for c in layout["conductors"]}
    if set(conductors) != set(METALS):
        raise SystemExit(f"layout conductors {sorted(conductors)} != {sorted(METALS)}")
    pts = [p for polys in conductors.values() for q in polys for p in q["outer"]]
    x0 = min(p[0] for p in pts) - MARGIN
    x1 = max(p[0] for p in pts) + MARGIN
    y0 = min(p[1] for p in pts) - MARGIN
    y1 = max(p[1] for p in pts) + MARGIN

    inputs, kinds = [], []
    z = 0.0
    for name, t, _, _ in STACK:
        inputs.append((3, occ.addBox(x0, y0, z, x1 - x0, y1 - y0, t)))
        kinds.append(("diel", name))
        z += t
    for name, (zb, zt, _) in METALS.items():
        for poly in conductors[name]:
            ext = occ.extrude([(2, plane(poly, Z0 + zb))], 0, 0, zt - zb)
            inputs.append(next(e for e in ext if e[0] == 3))
            kinds.append(("metal", name))
    z_lo, z_hi = Z0 + METALS["Metal1"][1], Z0 + METALS["TopMetal2"][0]
    for k, (px0, px1, py) in enumerate(PORTS):
        p = [occ.addPoint(x, py, zz) for x, zz in ((px0, z_lo), (px1, z_lo), (px1, z_hi), (px0, z_hi))]
        lines = [occ.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])]
        inputs.append((2, occ.addPlaneSurface([occ.addCurveLoop(lines)])))
        kinds.append(("port", f"port{k + 1}"))

    _, mapping = occ.fragment(inputs, [])
    occ.synchronize()

    metal_of = {}  # output volume -> metal layer
    for (kind, name), outs in zip(kinds, mapping):
        if kind == "metal":
            metal_of.update({t: name for d, t in outs if d == 3})
    volumes = {}  # dielectric name -> volume tags outside every conductor
    ports = {}
    for (kind, name), outs in zip(kinds, mapping):
        if kind == "diel":
            volumes[name] = [t for d, t in outs if d == 3 and t not in metal_of]
        elif kind == "port":
            ports[name] = [t for d, t in outs if d == 2]

    walls = {name: [] for name in METALS}
    outer, orphans = [], []
    port_tags = {t for ts in ports.values() for t in ts}
    bounds = (x0, y0, 0.0, x1, y1, z)
    for _, s in gmsh.model.getEntities(2):
        if s in port_tags:
            continue
        up = gmsh.model.getAdjacencies(2, s)[0]
        metals = {metal_of[v] for v in up if v in metal_of}
        diels = [v for v in up if v not in metal_of]
        if metals and diels:
            walls[metals.pop()].append(s)
        elif metals:
            orphans.append((2, s))  # inside the conductor union
        elif len(diels) == 1:
            bb = gmsh.model.getBoundingBox(2, s)
            on_outer = any(
                abs(bb[i] - bounds[j]) < 1e-3 and abs(bb[i + 3] - bounds[j]) < 1e-3
                for i in range(3)
                for j in (i, i + 3)
            )
            if on_outer:
                outer.append(s)
    occ.remove([(3, v) for v in metal_of])
    occ.remove(orphans, recursive=True)
    occ.synchronize()

    groups = []  # (dim, tag, name, entities)
    for name, tags in volumes.items():
        groups.append((3, len(groups) + 1, name, tags))
    for name, tags in list(walls.items()) + list(ports.items()) + [("outer", outer)]:
        groups.append((2, len(groups) + 1, name, tags))
    for dim, tag, name, tags in groups:
        if not tags:
            raise SystemExit(f"physical group {name} is empty")
        gmsh.model.addPhysicalGroup(dim, tags, tag)
        gmsh.model.setPhysicalName(dim, tag, name)

    near = [t for ts in list(walls.values()) + list(ports.values()) for t in ts]
    f = gmsh.model.mesh.field
    dist = f.add("Distance")
    f.setNumbers(dist, "SurfacesList", near)
    f.setNumber(dist, "Sampling", 60)
    th = f.add("Threshold")
    for key, value in (("InField", dist), ("SizeMin", h_c), ("SizeMax", h_max),
                       ("DistMin", 2.0), ("DistMax", 80.0)):
        f.setNumber(th, key, value)
    f.setAsBackgroundMesh(th)
    for key, value in (("Mesh.MeshSizeFromPoints", 0), ("Mesh.MeshSizeFromCurvature", 0),
                       ("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.Algorithm3D", 1)):
        gmsh.option.setNumber(key, value)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(str(out / "mesh.msh"))
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(str(out / "mesh22.msh"))
    n_tets = sum(
        len(tags)
        for _, ents in ((g[2], g[3]) for g in groups if g[0] == 3)
        for e in ents
        for tags in gmsh.model.mesh.getElements(3, e)[1]
    )
    return {name: tag for _, tag, name, _ in groups}, n_tets, [x0, y0, 0.0, x1, y1, z]


def geode_spec(order):
    spec = {
        "schema_version": 1,
        "mesh": {"path": "mesh.msh", "length_unit_m": 1e-6},
        "materials": [
            {"physical_group": n, "eps_r": [eps, 0.0], **({"conductivity_s_m": s} if s else {})}
            for n, _, eps, s in STACK
        ],
        "boundary_conditions": {
            "pec": ["outer"],
            "leontovich": [{"physical_group": n, "conductivity_s_m": v[2]} for n, v in METALS.items()],
        },
        "ports": [
            {"physical_group": f"port{k + 1}", "e_hat": [0.0, 0.0, 1.0], "resistance_ohm": PORT_R}
            for k in range(len(PORTS))
        ],
        "frequencies": {"unit": "ghz", "values": FREQS},
    }
    if order != 1:
        spec["element_order"] = order
    return spec


def palace_config(order, tags):
    return {
        "Problem": {"Type": "Driven", "Verbose": 2, "Output": f"postpro_p{order}"},
        "Model": {"Mesh": "mesh22.msh", "L0": 1e-6},
        "Domains": {
            "Materials": [
                {"Attributes": [tags[n]], "Permittivity": eps, "Permeability": 1.0, "Conductivity": s}
                for n, _, eps, s in STACK
            ]
        },
        "Boundaries": {
            "PEC": {"Attributes": [tags["outer"]]},
            "Conductivity": [
                {"Attributes": [tags[n]], "Conductivity": v[2], "Permeability": 1.0}
                for n, v in METALS.items()
            ],
            "LumpedPort": [
                {"Index": k + 1, "Attributes": [tags[f"port{k + 1}"]], "R": PORT_R,
                 "Direction": "+Z", "Excitation": k + 1}
                for k in range(len(PORTS))
            ],
        },
        "Solver": {
            "Order": order,
            "Driven": {"Samples": [{"Type": "Point", "Freq": FREQS}], "AdaptiveTol": 0.0},
            # The default real-valued preconditioner needs up to ~500 GMRES
            # iterations on this model; a complex coarse solve needs 1-2 at
            # p=1. The error estimator is not used, so it is cut short.
            "Linear": {"Type": "Default", "KSPType": "GMRES", "Tol": 1e-8, "MaxIts": 500,
                       "ComplexCoarseSolve": True, "EstimatorTol": 1e-2, "EstimatorMaxIts": 50},
        },
    }


def main():
    layout_path, out, level = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("General.Verbosity", 2)
    try:
        layout = json.loads(layout_path.read_text())
        tags, n_tets, domain = build(layout, out, level)
        version = gmsh.option.getString("General.Version")
    finally:
        gmsh.finalize()
    for order in (1, 2):
        (out / f"geode_p{order}.json").write_text(json.dumps(geode_spec(order), indent=1) + "\n")
        (out / f"palace_p{order}.json").write_text(json.dumps(palace_config(order, tags), indent=1) + "\n")
    info = {
        "level": level,
        "size_conductor_um": LEVELS[level][0],
        "size_max_um": LEVELS[level][1],
        "domain_um": domain,
        "n_tets": n_tets,
        "physical_tags": tags,
        "gmsh": version,
        "mesh_sha256": {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("mesh.msh", "mesh22.msh")},
    }
    (out / "mesh_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
