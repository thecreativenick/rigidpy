# rigidpy

A 2D rigid-body physics engine in pure Python, with a browser viewer to watch and poke the
simulation. The goal is the hard part of a physics engine: stacks that stand still,
chains and ragdolls held by joints, and fast objects that do not tunnel through walls.

## Status

Early scaffold. Done so far:

- Vector, rotation and transform types.
- Shapes: circles and convex polygons, with exact mass, centroid and moment of inertia.
- Narrow-phase collision with contact manifolds: circle-circle, polygon-circle (face,
  vertex and centre-inside cases) and polygon-polygon (separating axis test plus clipping of
  the incident edge, so a resting box gets two stable contact points). Contacts carry
  feature ids for warm starting.

## Planned milestones

1. Bodies and a world step: semi-implicit Euler, a sequential-impulse contact solver with
   friction, restitution, warm starting and Baumgarte or split-impulse position correction.
2. Broad phase: a dynamic AABB tree, compared against brute force for correctness and speed.
3. Joints: revolute (with limits and motors), distance, prismatic, weld.
4. Continuous collision detection (time of impact) for fast bodies, and sleeping islands.
5. A localhost viewer: canvas rendering over a WebSocket, drag bodies with the mouse, step,
   pause and replay, and live solver stats.

## Success bar

A pyramid of 20 rows of boxes settles and stays still (no drift, no jitter, then sleeps),
a 1 cm ball fired at 300 m/s never passes through a 5 cm wall, and 200 bodies step at 60 Hz
in real time.

## Development

```bash
pip install -e .[dev]
pytest
```
