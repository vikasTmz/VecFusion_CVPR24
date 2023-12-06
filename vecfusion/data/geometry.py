"""SVG geometry and four-channel raster targets for glyph diffusion."""

import io
import math
from xml.sax.saxutils import quoteattr

import cairosvg
import numpy as np
from defusedxml import ElementTree
from matplotlib import colormaps
from PIL import Image
from svgpathtools import CubicBezier, Line, QuadraticBezier, parse_path


def svg_control_points(svg: str, augment: bool = False) -> list[np.ndarray]:
    """Normalize SVG contours to a unit square and return cubic control points.

    Each contour has 3K+1 xy points. Lines and quadratic curves are represented
    as cubic segments; contour direction is preserved for nonzero filling.
    """
    root = ElementTree.fromstring(svg)
    viewbox = root.get("viewBox")
    if viewbox is None:
        raise ValueError("SVG glyphs must declare a viewBox.")
    values = np.asarray([float(x) for x in viewbox.replace(",", " ").split()])
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(values[2:] <= 0):
        raise ValueError("SVG viewBox must contain finite x, y, width, and height values.")
    center = values[:2] + values[2:] / 2
    scale = 0.9 / max(values[2:])
    contours = []
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if element.get("transform"):
            raise ValueError("Flatten SVG transforms before preparing the glyph dataset.")
        if tag in {
            "rect",
            "circle",
            "ellipse",
            "polygon",
            "polyline",
            "line",
            "text",
            "use",
            "image",
        }:
            raise ValueError(f"Convert SVG {tag} elements into paths before training.")
        if tag != "path":
            continue
        data = element.get("d", "").strip()
        if not data:
            continue
        for path in parse_path(data).continuous_subpaths():
            if not path:
                continue
            if not path.isclosed():
                raise ValueError("Glyph contours must be closed.")
            curves = []
            for segment in path:
                if isinstance(segment, CubicBezier):
                    curve = (segment.start, segment.control1, segment.control2, segment.end)
                elif isinstance(segment, QuadraticBezier):
                    curve = (
                        segment.start,
                        segment.start + 2 * (segment.control - segment.start) / 3,
                        segment.end + 2 * (segment.control - segment.end) / 3,
                        segment.end,
                    )
                elif isinstance(segment, Line):
                    if segment.start == segment.end:
                        continue
                    curve = (segment.start, segment.start, segment.end, segment.end)
                else:
                    raise ValueError("Convert SVG arcs into cubic curves before training.")
                curves.append(curve)
            if not curves:
                continue
            first = min(range(len(curves)), key=lambda i: (curves[i][0].imag, curves[i][0].real))
            curves = curves[first:] + curves[:first]
            points = [curves[0][0]] + [point for curve in curves for point in curve[1:]]
            xy = np.asarray([(point.real, point.imag) for point in points], dtype=np.float64)
            contours.append((xy - center) * scale + 0.5)
    if not contours:
        raise ValueError("SVG contains no nonempty closed contours.")
    contours.sort(key=lambda points: (points[0, 1], points[0, 0]))
    points = np.concatenate(contours)
    if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise ValueError("SVG control points must fit within its normalized viewBox.")
    if augment:
        factor = np.random.uniform(0.15, 1.0)
        contours = [(points - 0.5) * factor + 0.5 for points in contours]
        points = np.concatenate(contours)
        shift = np.random.uniform(-points.min(axis=0), 1.0 - points.max(axis=0))
        contours = [points + shift for points in contours]
    return [points.astype(np.float32) for points in contours]


def contours_to_svg(contours: list[np.ndarray], fill_rule: str = "nonzero") -> str:
    """Serialize unit-square cubic contours into a black, filled SVG glyph."""
    commands = []
    for points in contours:
        commands.append(f"M {points[0, 0]:.9g} {points[0, 1]:.9g}")
        for index in range(1, len(points), 3):
            commands.append("C " + " ".join(f"{v:.9g}" for v in points[index : index + 3].ravel()))
        commands.append("Z")
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1">'
        f'<path fill="black" fill-rule={quoteattr(fill_rule)} d={quoteattr(" ".join(commands))}/></svg>'
    )


def raster_fields(
    contours: list[np.ndarray], image_size: int, fill_rule: str = "nonzero"
) -> np.ndarray:
    """Return 4×H×W filled-glyph and ordered RGB point fields in [-1, 1]."""
    png = cairosvg.svg2png(
        bytestring=contours_to_svg(contours, fill_rule).encode(),
        output_width=image_size * 4,
        output_height=image_size * 4,
        background_color="white",
    )
    with Image.open(io.BytesIO(png)) as image:
        gray = (
            np.asarray(
                image.convert("L").resize(
                    (image_size, image_size),
                    Image.Resampling.LANCZOS,
                ),
                dtype=np.float32,
            )
            / 255
        )
    field = np.ones((image_size, image_size, 3), dtype=np.float32)
    palette = np.asarray(colormaps["plasma"].colors, dtype=np.float32)
    radius = 2
    for points in contours:
        count = len(points)
        indices = np.arange(count) * (len(palette) // max(count - 1, 1))
        indices[-1] = len(palette) - 1
        for point, color in zip(points[:-1], palette[np.minimum(indices, 255)][:-1]):
            x, y = (point * image_size).astype(int)
            left, right = max(0, x - radius), min(image_size, x + radius)
            top, bottom = max(0, y - radius), min(image_size, y + radius)
            if left >= right or top >= bottom:
                continue
            yy, xx = np.mgrid[top:bottom, left:right]
            alpha = np.maximum(0, 1 - np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / radius)[..., None]
            field[top:bottom, left:right] = (
                alpha * color + (1 - alpha) * field[top:bottom, left:right]
            )
    return np.concatenate((gray[None], field.transpose(2, 0, 1)), axis=0).astype(np.float32) * 2 - 1


def encode_vectors(
    contours: list[np.ndarray],
    max_points: int,
    max_paths: int,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode grid bits, subgrid offsets, and path bits with a feature loss mask."""
    count = sum(len(points) for points in contours)
    if count > max_points or len(contours) > max_paths:
        raise ValueError(
            f"Glyph has {count} points and {len(contours)} paths; limits are {max_points} and {max_paths}."
        )
    bits = int(math.log2(grid_size))
    xy = np.zeros((max_points, 2), dtype=np.float32)
    xy[:count] = np.concatenate(contours)
    ids = np.full(max_points, max_paths, dtype=np.int64)
    ids[:count] = np.repeat(np.arange(len(contours)), [len(points) for points in contours])
    grid = np.rint(xy * (grid_size - 1)).astype(np.int64)
    coordinate_bits = ((grid[..., None] >> np.arange(bits)) & 1).reshape(max_points, 2 * bits)
    offsets = (xy - grid / (grid_size - 1)) * (25 * grid_size / 16)
    path_bits = (ids[:, None] >> np.arange(3)) & 1
    features = np.concatenate((coordinate_bits * 2 - 1, offsets, path_bits * 2 - 1), axis=1).astype(
        np.float32
    )
    loss_mask = np.ones_like(features)
    features[count:, : 2 * bits + 2] = 0
    loss_mask[count:, : 2 * bits + 2] = 0
    return features.T.copy(), loss_mask.T.copy()


def svg_fill_rule(svg: str) -> str:
    """Read a uniform glyph fill rule from SVG presentation attributes."""
    root = ElementTree.fromstring(svg)
    if any("fill-rule" in node.get("style", "") for node in root.iter()):
        raise ValueError("Use a fill-rule presentation attribute instead of inline CSS.")
    rules = {node.get("fill-rule") for node in root.iter() if node.get("fill-rule")}
    if len(rules) > 1 or (rules and not rules <= {"nonzero", "evenodd"}):
        raise ValueError("SVG glyphs must use a single nonzero or evenodd fill rule.")
    return next(iter(rules), "nonzero")
