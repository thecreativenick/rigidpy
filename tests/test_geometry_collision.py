import math
import random

import pytest

from rigidpy import Circle, Polygon, Transform, Vec2, collide


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_box_mass_properties():
    md = Polygon.box(2.0, 1.0).mass_data(density=3.0)  # 4 x 2 box
    assert approx(md.mass, 24.0)
    assert md.center.close_to(Vec2(0, 0))
    assert approx(md.inertia, 24.0 * (16 + 4) / 12)


def test_offset_triangle_mass_properties():
    tri = Polygon([Vec2(0, 0), Vec2(3, 0), Vec2(0, 3)])
    md = tri.mass_data(1.0)
    assert approx(md.mass, 4.5)
    assert md.center.close_to(Vec2(1, 1))
    # Polar moment of a right isosceles triangle with legs a about its centroid: a^4 / 18
    assert approx(md.inertia, 3**4 / 18)


def test_clockwise_input_is_reordered_and_concave_rejected():
    p = Polygon([Vec2(0, 0), Vec2(0, 1), Vec2(1, 1), Vec2(1, 0)])
    assert all(n.length() == pytest.approx(1) for n in p.normals)
    assert p.vertices == [Vec2(1, 0), Vec2(1, 1), Vec2(0, 1), Vec2(0, 0)]
    assert p.normals[0].close_to(Vec2(1, 0))  # edge 0 is now the right side
    with pytest.raises(ValueError):
        Polygon([Vec2(0, 0), Vec2(2, 0), Vec2(1, 0.2), Vec2(2, 2), Vec2(0, 2)])
    with pytest.raises(ValueError):
        Polygon([Vec2(0, 0), Vec2(1, 0), Vec2(2, 0), Vec2(1, 1)])


def test_circle_circle():
    m = collide(Circle(1), Transform.of(0, 0), Circle(1), Transform.of(1.5, 0))
    assert m.normal.close_to(Vec2(1, 0))
    assert approx(m.contacts[0].depth, 0.5)
    assert m.contacts[0].point.close_to(Vec2(0.75, 0))
    assert collide(Circle(1), Transform.of(0, 0), Circle(1), Transform.of(2.01, 0)) is None


def test_polygon_circle_face_vertex_and_inside():
    box = Polygon.box(1, 1)
    # Face region, above the top face.
    m = collide(box, Transform.of(0, 0), Circle(0.5), Transform.of(0.3, 1.4))
    assert m.normal.close_to(Vec2(0, 1)) and approx(m.contacts[0].depth, 0.1)
    # Vertex region, diagonal from the top-right corner.
    d = 0.4 / math.sqrt(2)
    m = collide(box, Transform.of(0, 0), Circle(0.5), Transform.of(1 + d, 1 + d))
    assert m.normal.close_to(Vec2(1, 1).normalized())
    assert approx(m.contacts[0].depth, 0.1)
    assert collide(box, Transform.of(0, 0), Circle(0.5), Transform.of(1.4, 1.4)) is None
    # Center inside the box, closest to the right face.
    m = collide(box, Transform.of(0, 0), Circle(0.2), Transform.of(0.9, 0))
    assert m.normal.close_to(Vec2(1, 0)) and approx(m.contacts[0].depth, 0.3)
    # Swapped order flips the normal.
    m2 = collide(Circle(0.2), Transform.of(0.9, 0), box, Transform.of(0, 0))
    assert m2.normal.close_to(Vec2(-1, 0))


def test_resting_box_gets_two_contacts():
    ground = Polygon.box(5, 0.5)
    box = Polygon.box(0.5, 0.5)
    m = collide(ground, Transform.of(0, 0), box, Transform.of(1, 0.99))
    assert m.normal.close_to(Vec2(0, 1))
    assert len(m.contacts) == 2
    xs = sorted(c.point.x for c in m.contacts)
    assert approx(xs[0], 0.5) and approx(xs[1], 1.5)
    assert all(approx(c.depth, 0.01) for c in m.contacts)


def test_box_hanging_off_an_edge_is_clipped():
    ground = Polygon.box(1, 0.5)
    box = Polygon.box(0.5, 0.5)
    m = collide(ground, Transform.of(0, 0), box, Transform.of(1.2, 0.95))
    xs = sorted(c.point.x for c in m.contacts)
    assert len(xs) == 2 and approx(xs[0], 0.7) and approx(xs[1], 1.0)


def test_rotated_box_corner_contact():
    ground = Polygon.box(5, 0.5)
    box = Polygon.box(0.5, 0.5)
    h = 0.5 * math.sqrt(2)
    m = collide(ground, Transform.of(0, 0), box, Transform.of(0, 0.5 + h - 0.05, math.pi / 4))
    assert m.normal.close_to(Vec2(0, 1), 1e-9)
    assert len(m.contacts) == 1
    assert approx(m.contacts[0].depth, 0.05)
    assert m.contacts[0].point.close_to(Vec2(0, 0.475))


def test_separated_and_symmetric():
    a, b = Polygon.box(1, 1), Polygon.box(1, 1)
    assert collide(a, Transform.of(0, 0), b, Transform.of(2.001, 0, 0.0)) is None
    rng = random.Random(4)
    for _ in range(200):
        ta = Transform.of(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 6.3))
        tb = Transform.of(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 6.3))
        m1, m2 = collide(a, ta, b, tb), collide(b, tb, a, ta)
        assert (m1 is None) == (m2 is None)
        if m1:
            assert approx(m1.normal.length(), 1.0)
            depth1 = max(c.depth for c in m1.contacts)
            depth2 = max(c.depth for c in m2.contacts)
            # The reference face may differ (hysteresis), within its tolerance.
            assert depth1 == pytest.approx(depth2, rel=0.03, abs=0.002)
            assert m1.normal.dot(m2.normal) < 0
