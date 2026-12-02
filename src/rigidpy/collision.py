"""Narrow-phase collision detection that produces contact manifolds.

A manifold has a normal that points from shape A to shape B and one or two contact points,
each with its penetration depth. Polygon-polygon uses the separating axis test to find the
axis of least penetration, then clips the incident edge against the reference edge's side
planes (the approach in Box2D-lite), which gives stable two-point contacts for resting boxes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import Circle, Polygon, Transform, Vec2


@dataclass
class Contact:
    point: Vec2  # world space, halfway between the two surfaces
    depth: float  # > 0 means overlapping
    # Identifies the feature pair, so the solver can warm-start the same contact next step.
    feature: tuple = ()


@dataclass
class Manifold:
    normal: Vec2  # unit, from A to B
    contacts: list[Contact] = field(default_factory=list)


def collide(a, ta: Transform, b, tb: Transform) -> Manifold | None:
    if isinstance(a, Circle) and isinstance(b, Circle):
        return circle_circle(a, ta, b, tb)
    if isinstance(a, Polygon) and isinstance(b, Circle):
        return polygon_circle(a, ta, b, tb)
    if isinstance(a, Circle) and isinstance(b, Polygon):
        m = polygon_circle(b, tb, a, ta)
        if m is not None:
            m.normal = -m.normal
        return m
    if isinstance(a, Polygon) and isinstance(b, Polygon):
        return polygon_polygon(a, ta, b, tb)
    raise TypeError(f"no collider for {type(a).__name__} vs {type(b).__name__}")


def circle_circle(a: Circle, ta: Transform, b: Circle, tb: Transform) -> Manifold | None:
    pa, pb = ta.apply(a.offset), tb.apply(b.offset)
    d = pb - pa
    dist = d.length()
    r = a.radius + b.radius
    if dist >= r:
        return None
    normal = d * (1.0 / dist) if dist > 1e-12 else Vec2(0.0, 1.0)
    depth = r - dist
    point = pa + normal * (a.radius - depth * 0.5)
    return Manifold(normal, [Contact(point, depth, ("cc",))])


def polygon_circle(p: Polygon, tp: Transform, c: Circle, tc: Transform) -> Manifold | None:
    center_w = tc.apply(c.offset)
    center = tp.rot.inverse_apply(center_w - tp.pos)  # circle center in polygon space
    best_sep, best_i = -float("inf"), 0
    for i, (v, n) in enumerate(zip(p.vertices, p.normals)):
        s = n.dot(center - v)
        if s > c.radius:
            return None
        if s > best_sep:
            best_sep, best_i = s, i
    n_verts = len(p.vertices)
    v1, v2 = p.vertices[best_i], p.vertices[(best_i + 1) % n_verts]
    if best_sep < 1e-12:
        # Center inside the polygon: push out along the face of least penetration.
        normal_l = p.normals[best_i]
        depth = c.radius - best_sep
        surface_l = center - normal_l * best_sep
    else:
        # Center outside: the closest feature is the face or one of its two vertices.
        if (center - v1).dot(v2 - v1) <= 0:
            closest = v1
        elif (center - v2).dot(v1 - v2) <= 0:
            closest = v2
        else:
            closest = None
        if closest is None:
            normal_l = p.normals[best_i]
            depth = c.radius - best_sep
            surface_l = center - normal_l * best_sep
        else:
            d = center - closest
            dist = d.length()
            if dist > c.radius:
                return None
            normal_l = d * (1.0 / dist)
            depth = c.radius - dist
            surface_l = closest
    normal = tp.rot.apply(normal_l)
    surface = tp.apply(surface_l)
    point = surface + normal * (-depth * 0.5)
    return Manifold(normal, [Contact(point, depth, ("pc", best_i))])


def _max_separation(p1: Polygon, t1: Transform, p2: Polygon, t2: Transform) -> tuple[float, int]:
    """Largest separation of p2 from any face of p1, and that face's index."""
    best, best_i = -float("inf"), 0
    verts2 = [t2.apply(v) for v in p2.vertices]
    for i, (v, n) in enumerate(zip(p1.vertices, p1.normals)):
        nw = t1.rot.apply(n)
        vw = t1.apply(v)
        s = min(nw.dot(u - vw) for u in verts2)  # deepest vertex of p2 along this normal
        if s > best:
            best, best_i = s, i
    return best, best_i


def polygon_polygon(a: Polygon, ta: Transform, b: Polygon, tb: Transform) -> Manifold | None:
    sep_a, face_a = _max_separation(a, ta, b, tb)
    if sep_a > 0:
        return None
    sep_b, face_b = _max_separation(b, tb, a, ta)
    if sep_b > 0:
        return None
    # Prefer A's face unless B's is clearly better, so the choice does not flicker.
    flip = sep_b > 0.98 * sep_a + 0.001
    if flip:
        ref, tref, ref_face, inc, tinc = b, tb, face_b, a, ta
    else:
        ref, tref, ref_face, inc, tinc = a, ta, face_a, b, tb

    ref_n = tref.rot.apply(ref.normals[ref_face])
    # Incident face: the face of the other polygon most anti-parallel to the reference normal.
    inc_face = min(range(len(inc.normals)),
                   key=lambda i: tinc.rot.apply(inc.normals[i]).dot(ref_n))
    k = len(inc.vertices)
    incident = [(tinc.apply(inc.vertices[inc_face]), ("i", inc_face)),
                (tinc.apply(inc.vertices[(inc_face + 1) % k]), ("i", (inc_face + 1) % k))]

    r1 = tref.apply(ref.vertices[ref_face])
    r2 = tref.apply(ref.vertices[(ref_face + 1) % len(ref.vertices)])
    tangent = (r2 - r1).normalized()
    # Clip the incident edge to the slab between the reference edge's two end planes.
    incident = _clip(incident, -tangent, -tangent.dot(r1), ("r", ref_face, 0))
    if len(incident) < 2:
        return None
    incident = _clip(incident, tangent, tangent.dot(r2), ("r", ref_face, 1))
    if len(incident) < 2:
        return None

    normal = -ref_n if flip else ref_n
    contacts = []
    for p, feat in incident:
        sep = ref_n.dot(p - r1)
        if sep <= 0:
            point = p - ref_n * (sep * 0.5)
            contacts.append(Contact(point, -sep, (flip, ref_face, inc_face, feat)))
    return Manifold(normal, contacts) if contacts else None


def _clip(points, n: Vec2, offset: float, feature):
    """Keep the part of a segment where n.p <= offset (Sutherland-Hodgman, one plane)."""
    out = []
    (p0, f0), (p1, f1) = points
    d0, d1 = n.dot(p0) - offset, n.dot(p1) - offset
    if d0 <= 0:
        out.append((p0, f0))
    if d1 <= 0:
        out.append((p1, f1))
    if d0 * d1 < 0:
        t = d0 / (d0 - d1)
        out.append((p0 + (p1 - p0) * t, feature))
    return out
