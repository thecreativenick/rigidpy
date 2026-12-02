"""rigidpy: a 2D rigid-body physics engine with a browser viewer."""

from .collision import Contact, Manifold, collide
from .geometry import Circle, MassData, Polygon, Rot, Transform, Vec2

__version__ = "0.0.1"
__all__ = [
    "Circle", "Contact", "Manifold", "MassData", "Polygon", "Rot", "Transform", "Vec2",
    "collide",
]
