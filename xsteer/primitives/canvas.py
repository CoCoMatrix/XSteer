import hashlib
import importlib.util
import io
import math
from pathlib import Path

from xsteer.primitives import draw
from xsteer.schema import CanvasSlot

KINDS = ("box", "trace", "point", "contact")
JPEG_QUALITY = 92
# The contact star: red, black rim, drawn last. Sizes are percent
# of the frame's short side, like draw.STYLES["area"]; the inner radius is 0.45 of the outer.
CONTACT_COLOR = (255, 48, 48)
CONTACT_RADIUS = 2.5
CONTACT_CORE = 0.6


def star(center, radius, inner=0.45):
    """The ten corners of a five-pointed star with one point straight up."""
    return [
        (
            center[0] + (radius if i % 2 == 0 else inner * radius) * math.sin(i * math.pi / 5),
            center[1] - (radius if i % 2 == 0 else inner * radius) * math.cos(i * math.pi / 5),
        )
        for i in range(10)
    ]


def draw_contacts(canvas, points):
    """Draw each contact point as a star over the vendored marks (draw.py is not edited)."""
    radius = CONTACT_RADIUS * min(canvas.size) / 100
    for color, part in (((0, 0, 0), 1.0), (CONTACT_COLOR, CONTACT_CORE)):
        canvas.paste(
            color,
            mask=draw.matte(
                canvas.size,
                lambda pen, k, part=part: [
                    pen.polygon(star((k * x, k * y), part * k * radius), fill=255)
                    for x, y in points
                ],
            ),
        )
    return canvas


def canvas_from_report(report, kinds=KINDS):
    """The ok marks of a steer.json report as a CanvasSlot, or None when none is ok.

    Normalizes the stored pixels (not the 6-digit xy_normalized), so draw_canvas gets the
    stored pixels back exactly.
    """
    width, height = report["frame_size"]

    def unit(xy):
        return (xy[0] / (width - 1), xy[1] / (height - 1))

    marks = {}
    if "box" in kinds and report["box"]["status"] == "ok":
        xyxy = report["box"]["xyxy"]
        marks["box"] = (*unit(xyxy[:2]), *unit(xyxy[2:]))
    if "point" in kinds and report["point"]["status"] == "ok":
        marks["point"] = unit(report["point"]["xy"])
    if "trace" in kinds and report["trace"]["status"] == "ok":
        marks["trace"] = [
            [unit(entry["xy"]) for entry in track["path"]] for track in report["trace"]["tracks"]
        ]
    # Reports before profile v7 have no contact mark.
    if "contact" in kinds and report.get("contact", {}).get("status") == "ok":
        marks["contact"] = [unit(entry["xy"]) for entry in report["contact"]["points"]]
    return CanvasSlot(camera=report["camera"], **marks) if marks else None


def draw_canvas(image, canvas):
    """Pixels are rounded the way rules.marks stores them (box 0.1 px, point and trace 0.01 px)."""
    width, height = image.size

    def pixel(xy, digits):
        return [round(xy[0] * (width - 1), digits), round(xy[1] * (height - 1), digits)]

    report = {kind: {"status": "absent"} for kind in KINDS}
    if canvas.box is not None:
        xyxy = pixel(canvas.box[:2], 1) + pixel(canvas.box[2:], 1)
        report["box"] = {"status": "ok", "xyxy": xyxy}
    if canvas.point is not None:
        report["point"] = {"status": "ok", "xy": pixel(canvas.point, 2)}
    if canvas.trace is not None:
        tracks = [{"path": [{"xy": pixel(xy, 2)} for xy in path]} for path in canvas.trace]
        report["trace"] = {"status": "ok", "tracks": tracks}
    drawn = draw.draw(image, report, KINDS, style="area", scale=1.0)
    if canvas.contact is not None:
        drawn = draw_contacts(drawn, [pixel(xy, 2) for xy in canvas.contact])
    return drawn


# ------------------------------------------------------------------ canvas renderers
# A renderer turns a frame and S2's marks into the images S1 gets:
#     render(image: PIL.Image.Image, marks: dict) -> {name: PIL.Image.Image}
# marks is a CanvasSlot as a plain dict (unit coordinates); "canvas" is required and becomes
# steer.canvas.image_jpeg, the other names steer.canvas.element_jpegs. The default is g1
# (render below); `evaluate.py --canvas-renderer file.py` takes another, and a training
# pipeline calls the same file through render_jpegs. examples/canvas_renderers/g1.py is a
# self-contained copy of the default to start from.


def render(image, marks):
    """The default renderer: g1 (canvas_jpeg's drawing), all marks and each mark alone."""
    canvas = CanvasSlot(**marks)
    images = {"canvas": draw_canvas(image, canvas)}
    for kind in KINDS:
        value = getattr(canvas, kind)
        if value is not None:
            images[kind] = draw_canvas(image, CanvasSlot(camera=canvas.camera, **{kind: value}))
    return images


def load_renderer(path=None):
    """render() of a renderer file, or the default g1 renderer when path is None."""
    if path is None:
        return render
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location(f"canvas_renderer_{digest[:12]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "render", None)):
        raise ValueError(f"{path} defines no render(image, marks)")
    return module.render


def render_jpegs(renderer, image, canvas):
    """{name: JPEG bytes} of renderer(image, canvas marks), encoded like canvas_jpeg."""
    images = renderer(image, canvas.model_dump())
    if "canvas" not in images:
        raise ValueError("a canvas renderer must return a 'canvas' image")
    out = {}
    for name, drawn in images.items():
        buffer = io.BytesIO()
        drawn.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
        out[name] = buffer.getvalue()
    return out


def canvas_jpeg(image, canvas):
    """The bytes S1 sees, in training and in evaluation: the drawn frame as a quality-92 JPEG.

    Without a canvas it is the frame itself, encoded the same way.
    """
    drawn = image.convert("RGB") if canvas is None else draw_canvas(image, canvas)
    buffer = io.BytesIO()
    drawn.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()
