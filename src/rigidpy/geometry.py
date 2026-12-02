"""2D vectors, rotations and shapes with their mass properties."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Vec2:
    x: float
    y: float

    def __add__(self, o: "Vec2") -> "Vec2":
        return Vec2(self.x + o.x, self.y + o.y)

    def __sub__(self, o: "Vec2") -> "Vec2":
        return Vec2(self.x - o.x, self.y - o.y)

    def __mul__(self, s: float) -> "Vec2":
        return Vec2(self.x * s, self.y * s)

    __rmul__ = __mul__

    def __neg__(self) -> "Vec2":
        return Vec2(-self.x, -self.y)

    def dot(self, o: "Vec2") -> float:
        return self.x * o.x + self.y * o.y

    def cross(self, o: "Vec2") -> float:
        """z component of the 3D cross product."""
        return self.x * o.y - self.y * o.x

    def perp(self) -> "Vec2":
        """Rotated 90 degrees counter-clockwise."""
        return Vec2(-self.y, self.x)

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        n = self.length()
        if n == 0:
            raise ZeroDivisionError("cannot normalize the zero vector")
        return Vec2(self.x / n, self.y / n)

    def close_to(self, o: "Vec2", tol: float = 1e-9) -> bool:
        return abs(self.x - o.x) <= tol and abs(self.y - o.y) <= tol


ZERO = Vec2(0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Rot:
    """A rotation stored as (cos, sin) so it is not recomputed for every vertex."""

    c: float
    s: float

    @staticmethod
    def from_angle(angle: float) -> "Rot":
        return Rot(math.cos(angle), math.sin(angle))

    def apply(self, v: Vec2) -> Vec2:
        return Vec2(self.c * v.x - self.s * v.y, self.s * v.x + self.c * v.y)

    def inverse_apply(self, v: Vec2) -> Vec2:
        return Vec2(self.c * v.x + self.s * v.y, -self.s * v.x + self.c * v.y)


@dataclass(frozen=True, slots=True)
class Transform:
    pos: Vec2
    rot: Rot

    @staticmethod
    def of(x: float, y: float, angle: float = 0.0) -> "Transform":
        return Transform(Vec2(x, y), Rot.from_angle(angle))

    def apply(self, v: Vec2) -> Vec2:
        return self.rot.apply(v) + self.pos


@dataclass(frozen=True)
class MassData:
    mass: float
    center: Vec2  # in body-local coordinates
    inertia: float  # about the center of mass


class Circle:
    def __init__(self, radius: float, offset: Vec2 = ZERO):
        if radius <= 0:
            raise ValueError("radius must be positive")
        self.radius = radius
        self.offset = offset

    def mass_data(self, density: float) -> MassData:
        m = density * math.pi * self.radius ** 2
        return MassData(m, self.offset, 0.5 * m * self.radius ** 2)


class Polygon:
    """A convex polygon with vertices in counter-clockwise order (body-local coordinates)."""

    def __init__(self, vertices: list[Vec2]):
        if len(vertices) < 3:
            raise ValueError("a polygon needs at least 3 vertices")
        verts = list(vertices)
        if _signed_area(verts) < 0:
            verts.reverse()
        n = len(verts)
        for i in range(n):
            a, b, c = verts[i], verts[(i + 1) % n], verts[(i + 2) % n]
            if (b - a).cross(c - b) <= 1e-12:
                raise ValueError("polygon must be strictly convex (no reflex or collinear vertices)")
        self.vertices = verts
        # Outward normal of edge i (from vertex i to i + 1): the edge turned clockwise.
        self.normals = [Vec2(e.y, -e.x).normalized()
                        for e in (verts[(i + 1) % n] - verts[i] for i in range(n))]

    @staticmethod
    def box(half_w: float, half_h: float) -> "Polygon":
        return Polygon([Vec2(-half_w, -half_h), Vec2(half_w, -half_h),
                        Vec2(half_w, half_h), Vec2(-half_w, half_h)])

    def mass_data(self, density: float) -> MassData:
        # Split into triangles from the first vertex (works for convex polygons).
        area = 0.0
        center = ZERO
        inertia_origin = 0.0
        o = self.vertices[0]
        for i in range(1, len(self.vertices) - 1):
            e1 = self.vertices[i] - o
            e2 = self.vertices[i + 1] - o
            d = e1.cross(e2)
            tri = 0.5 * d
            area += tri
            center = center + (e1 + e2) * (tri / 3.0)
            ix = e1.x * e1.x + e2.x * e1.x + e2.x * e2.x
            iy = e1.y * e1.y + e2.y * e1.y + e2.y * e2.y
            inertia_origin += (d / 12.0) * (ix + iy)
        mass = density * area
        local_c = center * (1.0 / area)
        # Parallel axis theorem: move inertia from vertex 0 to the centroid.
        inertia = density * inertia_origin - mass * local_c.dot(local_c)
        return MassData(mass, local_c + o, inertia)


def _signed_area(verts: list[Vec2]) -> float:
    return 0.5 * sum(verts[i].cross(verts[(i + 1) % len(verts)]) for i in range(len(verts)))
