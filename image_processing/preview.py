"""Helpers for displaying tracking results."""

import math

from PySide6 import QtWidgets


def create_axis_ellipse(x, y, length, width, angle):
    ellipse = QtWidgets.QGraphicsEllipseItem(
        x - length / 2, y - width / 2, length, width
    )
    ellipse.setTransformOriginPoint(x, y)
    # Qt uses image coordinates (y down), opposite to the angle's Cartesian y.
    ellipse.setRotation(-math.degrees(angle))
    return ellipse
