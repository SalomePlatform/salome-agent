---
name: hole-to-node
description: >
  Shell (surface) mesh of a flat plate or face whose holes are left out and
  replaced by one mesh node at each hole centre, for example a bolt hole that
  becomes a node for a spring, rigid element or point load. Use it when the
  request asks to replace, fill or remove holes but keep a node at their
  centre. Two stages: one GEOM stage builds the face without the holes and
  imprints a vertex at each hole centre (SHAPER has no tool for this), one
  SMESH stage meshes it and groups the centre nodes.
modules: geom, smesh
tools: make_profile_face, make_face_from_wires, make_point, partition, get_subshapes, mesh_surface, name_subshapes, group_on_geometry
---
# Replace a hole with a node

The node only appears in the mesh if the hole centre is a vertex of the shape
being meshed. A point built next to the face is not enough: it must be
imprinted in the face. The face is then meshed as one surface, with no hole,
and the mesher puts a node on every vertex of the face, the imprinted ones
included.

## CAD stage (GEOM)

1. Find the hole centres:
   - from the request, when it gives them;
   - from an existing plate (an earlier stage's result): get_subshapes of its
     edges; a round hole is a circular edge whose centre is the hole centre
     (its length is pi times the diameter).
2. Build the face WITHOUT the holes: make_profile_face with the outer outline
   only (or make_face_from_wires with only the outer wire). For a plate with
   a thickness, build the mid-plane face: shell elements carry the thickness
   as a property, not as geometry.
3. make_point at each hole centre, on the plane of the face.
4. partition(shapes=[face], tools=[every point]). The result is the face with
   the points as inner vertices.
5. get_subshapes(result, "vertex", where="all"): the hole centres must be in
   the list, inside the outline. A missing centre means its point is off the
   face (wrong z, or outside the outline): fix it and partition again.
6. Finish with the partition as the result.

## Mesh stage (SMESH)

1. create_mesh on the partition.
2. mesh_surface(mesh, max_size=...), with quads=true for a mostly quadrangle
   shell mesh. NETGEN places a node exactly on each inner vertex.
3. get_subshapes(partition, "vertex", where="all"), pick the ids at the hole
   centres, name_subshapes them as one group (e.g. "hole_nodes"), then
   group_on_geometry(mesh, "hole_nodes"): a node group the solver reads to
   attach the spring, rigid element or load.
4. compute. The reply lists the group with one node per hole; anything else
   means a centre is not a vertex of the face (CAD step 5).

## Notes for the user

- In the SALOME window, single nodes do not show in the default shaded mesh
  display: select the mesh, right-click in the 3D view, Numbering > Display
  nodes #, or show the hole_nodes group.
- To keep the hole AND add a centre node (a spider of rigid elements to the
  hole edge), this procedure does not apply: the centre is then outside the
  face and its node is not connected to the shell. Say so instead of
  following these steps.
