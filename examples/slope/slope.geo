// 10 m high, 45-degree slope as a plane-strain slice, meshed with Gmsh.
// Generate the mesh with:  gmsh -3 slope.geo -o slope.msh
// The cross-section lies in the x-z plane and is extruded 1 m in y with
// one layer of hexahedral zones.
lc = 1.0;
Point(1) = {0, 0, 0, lc};
Point(2) = {40, 0, 0, lc};
Point(3) = {40, 0, 10, lc};
Point(4) = {25, 0, 10, lc};
Point(5) = {15, 0, 20, lc};
Point(6) = {0, 0, 20, lc};
Line(1) = {1, 2}; // base
Line(2) = {2, 3}; // right side
Line(3) = {3, 4}; // ground surface below the toe
Line(4) = {4, 5}; // slope face
Line(5) = {5, 6}; // ground surface above the crest
Line(6) = {6, 1}; // left side
Curve Loop(1) = {1, 2, 3, 4, 5, 6};
Plane Surface(1) = {1};
Mesh.RecombineAll = 1;
Mesh.RecombinationAlgorithm = 1;
Mesh.Algorithm = 8;
Recombine Surface {1};
out[] = Extrude {0, 1, 0} { Surface{1}; Layers{1}; Recombine; };
Physical Volume("soil") = {out[1]};
Physical Surface("base") = {out[2]};
Physical Surface("right") = {out[3]};
Physical Surface("left") = {out[7]};
Physical Surface("front") = {1};
Physical Surface("back") = {out[0]};
Physical Surface("face") = {out[5]};
Mesh.MshFileVersion = 4.1;
