// Single-ridge rectangular guide a × b × d with a centered ridge of width rw
// and height rh on the y = 0 wall, for the p=2 TM-guard non-rectangular
// measurement (issue #891). Unstructured tets; mesh size lc at the z = 0
// (port) face and lc1 at z = d.
// Physical groups: 3-D "domain", 2-D "walls" (all faces).
//
// gmsh reference/gmsh/guide_ridge.geo -3 -format msh41 -setnumber a 2 \
//   -setnumber b 1 -setnumber rw 0.6 -setnumber rh 0.4 -setnumber d 1.0 \
//   -setnumber lc 0.4 -setnumber lc1 0.4 -o out.msh
SetFactory("OpenCASCADE");
If (!Exists(lc)) lc = 0.3; EndIf
If (!Exists(lc1)) lc1 = lc; EndIf
If (!Exists(a)) a = 2.0; EndIf
If (!Exists(b)) b = 1.0; EndIf
If (!Exists(rw)) rw = 0.6; EndIf
If (!Exists(rh)) rh = 0.4; EndIf
If (!Exists(d)) d = 1.0; EndIf
Box(1) = {0, 0, 0, a, b, d};
Box(2) = {0.5 * (a - rw), 0, 0, rw, rh, d};
BooleanDifference(3) = { Volume{1}; Delete; }{ Volume{2}; Delete; };
eps = 1e-6;
p0() = Point In BoundingBox{-eps, -eps, -eps, a + eps, b + eps, eps};
MeshSize{ p0() } = lc;
p1() = Point In BoundingBox{-eps, -eps, d - eps, a + eps, b + eps, d + eps};
MeshSize{ p1() } = lc1;
Mesh.ElementOrder = 1;
Mesh.Algorithm3D = 1;
Physical Volume("domain") = {3};
Physical Surface("walls") = Surface{:};
