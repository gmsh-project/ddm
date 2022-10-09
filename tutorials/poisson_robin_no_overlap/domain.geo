// Gmsh project created on Fri Oct  7 15:45:08 2022
//+
Point(1) = {0, 0, 0, 0.05};
//+
Point(2) = {1, 0, 0, 0.05};
//+
Point(3) = {2, 0, 0, 0.05};
//+
Point(4) = {2, 1, 0, 0.05};
//+
Point(5) = {1, 1, 0, 0.05};
//+
Point(6) = {0, 1, 0, 0.05};
//+
Line(1) = {1, 2};
//+
Line(2) = {2, 3};
//+
Line(3) = {4, 3};
//+
Line(4) = {4, 5};
//+
Line(5) = {5, 6};
//+
Line(6) = {6, 1};
//+
Line(7) = {2, 5};
//+
Physical Curve("left", 8) = {6};
//+
Physical Curve("interface", 9) = {7};
//+
Physical Curve("right", 10) = {3};
//+
Curve Loop(1) = {6, 1, 7, 5};
//+
Plane Surface(1) = {1};
//+
Curve Loop(2) = {4, -7, 2, -3};
//+
Plane Surface(2) = {2};
//+
Physical Surface("omega0", 11) = {1};
//+
Physical Surface("omega1", 12) = {2};
