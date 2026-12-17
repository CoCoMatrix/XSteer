"""Example canvas renderer: the g1 drawing (profile v7) as one self-contained file.

A canvas renderer turns the frame S2 refers to and S2's marks into the images S1 gets.
Evaluation takes one with `scripts/evaluate.py --canvas-renderer <file.py>`; a training
pipeline calls the same file on the same inputs (the subtask's start frame and the marks of
its steer.json), so what a policy trains on and what it sees in evaluation are drawn by the
same code. Copy this file and change the drawing to try another look.

Contract (xsteer.primitives.canvas.load_renderer):

    render(image: PIL.Image.Image, marks: dict) -> dict[str, PIL.Image.Image]

    marks   CanvasSlot as a plain dict, coordinates x/(W-1), y/(H-1) in [0, 1]:
            camera, box (x0, y0, x1, y1) | None, point (x, y) | None,
            trace [[(x, y), ...], ...] | None (1-2 paths of 2-9 points, each from its gripper),
            contact [(x, y), ...] | None (1-2 points)
    returns {name: image}; "canvas" is required (observation steer.canvas.image_jpeg), every
            other name goes to steer.canvas.element_jpegs[name]. The loop JPEG-encodes them
            (quality 92); a training pipeline should do the same (render_jpegs).

This file reproduces xsteer.primitives.canvas.draw_canvas byte for byte (tests check it): the
box as a translucent area with a solid rim, the trace as a wide round stroke with a white start
dot and an arrowhead, the point as a yellow disc with a dark rim, the contact as a red star.
Sizes are percent of the frame's short side. Besides "canvas" it returns each mark alone.
"""

import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

BOX_COLOR = (255, 48, 48)
TRACE_COLOR = (40, 220, 90)
POINT_COLOR = (255, 214, 0)
CONTACT_COLOR = (255, 48, 48)
# percent of the short side
BOX_RIM = 0.6
BOX_FILL = 0.5  # opacity of the box area
TRACE_WIDTH = 2.4
POINT_RADIUS = 3.2
CONTACT_RADIUS = 2.5
CONTACT_CORE = 0.6  # red part of the star, the rest of its radius is a black rim
OVERSAMPLE = 2  # antialiasing of strokes, discs and stars


# ----------------------------------------------------------------------------- geometry


def to_pixels(marks, width, height):
    """Unit marks -> pixels, rounded the way g1 stores them (box 0.1 px, others 0.01 px)."""

    def px(xy, digits):
        return (round(xy[0] * (width - 1), digits), round(xy[1] * (height - 1), digits))

    box = marks.get("box")
    return {
        "box": None if box is None else (*px(box[:2], 1), *px(box[2:], 1)),
        "point": None if marks.get("point") is None else px(marks["point"], 2),
        "trace": [[px(xy, 2) for xy in path] for path in marks.get("trace") or []],
        "contact": [px(xy, 2) for xy in marks.get("contact") or []],
    }


def route(points, steps=4):
    """A Catmull-Rom curve through a trace's points (straight for two points)."""
    points = [tuple(p) for p in points]
    if len(points) < 3:
        return points
    p = np.asarray(points, float)
    padded = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    curve = []
    for at in range(len(p) - 1):
        a, b, c, d = padded[at : at + 4]
        for t in np.arange(steps) / steps:
            curve.append(
                0.5
                * (
                    2 * b
                    + (c - a) * t
                    + (2 * a - 5 * b + 4 * c - d) * t * t
                    + (3 * b - a - 3 * c + d) * t**3
                )
            )
    return [(float(x), float(y)) for x, y in curve] + [points[-1]]


# ---------------------------------------------------------------------------- painting


def matte(size, paint):
    """Antialiased coverage (mode L) of what paint(pen, k) draws at k times the frame size."""
    layer = Image.new("L", (size[0] * OVERSAMPLE, size[1] * OVERSAMPLE), 0)
    paint(ImageDraw.Draw(layer), OVERSAMPLE)
    return layer.reduce(OVERSAMPLE)


def disc(pen, xy, radius):
    pen.ellipse((xy[0] - radius, xy[1] - radius, xy[0] + radius, xy[1] + radius), fill=255)


def stroke(pen, points, width):
    """A round stroke from a disc at the first point to an arrowhead at the last. An
    effector that barely moved gets no arrowhead."""
    tip = points[-1]
    length = 2.6 * width
    body = list(points[:-1])
    while len(body) > 1 and math.dist(body[-1], tip) < length:
        body.pop()  # the stroke ends in the arrowhead's base
    reach = math.dist(body[-1], tip)
    if reach < width / 2:
        body.append(tip)
    else:
        ux, uy = (tip[0] - body[-1][0]) / reach, (tip[1] - body[-1][1]) / reach
        base = (tip[0] - length * ux, tip[1] - length * uy)
        half = 1.5 * width
        pen.polygon(
            [
                tip,
                (base[0] - half * uy, base[1] + half * ux),
                (base[0] + half * uy, base[1] - half * ux),
            ],
            fill=255,
        )
        if reach > length:
            body.append(base)
    if len(body) > 1:
        pen.line(body, fill=255, width=max(1, round(width)), joint="curve")
    for xy in body:
        disc(pen, xy, width / 2)
    disc(pen, points[0], 1.15 * width)


def star(center, radius, inner=0.45):
    return [
        (
            center[0] + (radius if i % 2 == 0 else inner * radius) * math.sin(i * math.pi / 5),
            center[1] - (radius if i % 2 == 0 else inner * radius) * math.cos(i * math.pi / 5),
        )
        for i in range(10)
    ]


def draw(image, px):
    """The frame with the given pixel marks drawn on it, in the order box, trace, point,
    contact (later marks cover earlier ones)."""
    canvas = image.convert("RGB")
    unit = min(canvas.size) / 100

    def at(xy, k):
        return (k * xy[0], k * xy[1])

    if px["box"] is not None:
        region = Image.new("L", canvas.size, 0)
        ImageDraw.Draw(region).rectangle(px["box"], fill=255)
        inside = region
        for _ in range(max(1, round(BOX_RIM * unit))):
            inside = inside.filter(ImageFilter.MinFilter(3))
        canvas.paste(BOX_COLOR, mask=inside.point(lambda value: round(value * BOX_FILL)))
        canvas.paste(BOX_COLOR, mask=ImageChops.subtract(region, inside))
    if px["trace"]:
        width = TRACE_WIDTH * unit
        tracks = [route(path) for path in px["trace"]]
        canvas.paste(
            TRACE_COLOR,
            mask=matte(
                canvas.size,
                lambda pen, k: [
                    stroke(pen, [at(xy, k) for xy in points], k * width) for points in tracks
                ],
            ),
        )
        canvas.paste(  # a white core marks where each trace starts
            (255, 255, 255),
            mask=matte(
                canvas.size,
                lambda pen, k: [disc(pen, at(points[0], k), 0.6 * k * width) for points in tracks],
            ),
        )
    if px["point"] is not None:
        radius = POINT_RADIUS * unit
        for color, part in (((0, 0, 0), 1.0), (POINT_COLOR, 0.78)):
            canvas.paste(
                color,
                mask=matte(
                    canvas.size,
                    lambda pen, k, part=part: disc(pen, at(px["point"], k), part * k * radius),
                ),
            )
    if px["contact"]:
        radius = CONTACT_RADIUS * unit
        for color, part in (((0, 0, 0), 1.0), (CONTACT_COLOR, CONTACT_CORE)):
            canvas.paste(
                color,
                mask=matte(
                    canvas.size,
                    lambda pen, k, part=part: [
                        pen.polygon(star((k * x, k * y), part * k * radius), fill=255)
                        for x, y in px["contact"]
                    ],
                ),
            )
    return canvas


# ------------------------------------------------------------------------------- entry


def render(image, marks):
    """{"canvas": every mark, <kind>: that mark alone} for the kinds present."""
    px = to_pixels(marks, *image.size)
    empty = {"box": None, "point": None, "trace": [], "contact": []}
    images = {"canvas": draw(image, px)}
    for kind in ("box", "trace", "point", "contact"):
        if px[kind]:
            images[kind] = draw(image, {**empty, kind: px[kind]})
    return images
