---
name: o-grid-mesh
description: >
  Structured O-grid (O-type, butterfly) hexahedral or quadrangle mesh of a
  cylinder, rod, pipe section or disk: an inner square block surrounded by
  four curved blocks, so a round section meshes in hexahedra with no
  degenerate cells at the centre. Use it when the request asks for an O-grid,
  an O-type or butterfly mesh, or a structured hexa/quad mesh of a round
  section. Two stages: one SHAPER stage builds the blocked shape (one sketch,
  then extrude for a 3D cylinder), one SMESH stage meshes it.
modules: shaper, smesh
tools: create_sketch, sketch_add, close_sketch, make_face, extrude, partition, mesh_hexa, edge_segments, set_algorithm, set_hypothesis, get_subshapes, name_subshapes
---
# O-grid mesh of a round section

An O-grid splits a circle of radius R into five four-sided blocks: a centre
square of half-side a, and four sectors between the square and the circle,
bounded by the diagonals from the square's corners to the circle. Every block
has four sides, so SMESH maps a regular quadrangle grid on each face and,
extruded, a hexahedron grid in each solid. The edges are shared between
blocks, so the grids match across them.

Unless the request gives it, take a = 0.4 R (between 0.3 R and 0.5 R works;
smaller makes the centre cells small, larger makes the sector cells skewed).
Below, d = R / sqrt(2) (0.70711 R): the diagonal end points (+-d, +-d) on the
circle. Use calc for d and the other numbers.

## CAD stage (SHAPER)

1. create_sketch on the plane of the section (XOY for a cylinder along Z).
2. sketch_add, in one call, with the centre at the origin (shift every point
   for another centre):
   - the circle as FOUR arcs whose ends are the diagonal end points, never
     one circle entity:
     {id: A1, type: arc, center: [0, 0], start: [d, -d], end: [d, d]}
     {id: A2, type: arc, center: [0, 0], start: [d, d], end: [-d, d]}
     {id: A3, type: arc, center: [0, 0], start: [-d, d], end: [-d, -d]}
     {id: A4, type: arc, center: [0, 0], start: [-d, -d], end: [d, -d]}
     A full circle has a seam vertex at (R, 0); that vertex splits one
     sector's outer side in two, the sector gets five sides, and the hexa
     algorithm fails on it ("Can't find 8 corners of a block").
   - the centre square: {id: S, type: polyline, points: [[-a, -a], [a, -a],
     [a, a], [-a, a]], closed: true}
   - the four diagonals: lines from [a, a] to [d, d], [-a, a] to [-d, d],
     [-a, -a] to [-d, -d], [a, -a] to [d, -d].
3. close_sketch. The reply must list exactly 5 regions: four sectors of equal
   area and the centre square (area 4 a^2, inside [0, 0]). Other counts mean
   an end point is off: fix the sketch before going on.
4. The shape:
   - 3D (cylinder of height H): extrude the whole sketch by H. The result is
     ONE compsolid of 5 solids that already share their faces: no partition
     is needed. shape_info shows 22 faces.
   - 2D (disk or cross-section only): make_face once PER REGION (five calls,
     one region index each: a make_face with several regions fuses them into
     one face and loses the blocks), then partition the five faces into one
     result (5 faces).
   - Annulus or pipe wall (a hole in the middle): draw the inner boundary as
     four arcs of the inner radius ending on the diagonals instead of the
     square, and leave the centre region out: make_face for the four sectors
     only, extrude each by H, then partition the four solids.
5. Finish with the extrusion (or the partition) as the result. Do not fuse the
   blocks: a fuse removes the inner faces the mesh needs.

## Mesh stage (SMESH)

1. create_mesh on the blocked shape.
2. 3D: mesh_hexa(mesh, segments=n). n is the number of segments on each side
   of the square, each quarter arc, each diagonal and along the height. Take
   n of at least 8: the straight segments cut the arcs, and with fewer than
   about 8 per quarter the mesh volume falls more than 1% below the
   cylinder's, which finish_stage refuses.
   2D: set_algorithm(dimension 1, segment), set_hypothesis(number_of_segments,
   {count: n}), set_algorithm(dimension 2, quadrangle), set_hypothesis(
   quadrangle_parameters, {type: quadrangle_preference}).
3. Optional radial refinement (finer cells toward the wall): get_subshapes of
   the edges; the radial edges are the 8 (3D) or 4 (2D) edges of length
   R - a*sqrt(2). name_subshapes them as one group, then edge_segments(on
   [group], count=m, ratio=r). Give every radial edge the same count, or the
   blocks no longer match. A ratio grades from each edge's own start, so
   check the cell sizes in compute's quality figures; flip the ratio (1/r) if
   they grow the wrong way.
4. compute. A clean O-grid has no errors and only quadrangles (2D) or
   hexahedra (3D). With uniform n: 2D gives 5 n^2 quadrangles; 3D gives
   5 n^3 hexahedra (with radial count m: n^3 + 4 n^2 m). A "Can't find 8
   corners of a block" error names a solid with a face that is not four-sided:
   go back to the sketch (most often a full circle instead of four arcs).
5. Group boundary faces (wall, inlet, outlet) with name_subshapes and
   group_on_geometry only if the request asks for them.
