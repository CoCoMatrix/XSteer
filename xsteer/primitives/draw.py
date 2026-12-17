"""g1 drawing: colors, line styles and shapes of the visual primitives.

This is the drawing code that produced the training annotations' overlay.jpg, kept byte for byte
so that evaluation canvases match training. Do not edit or reformat it.
"""
import math
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

def normalized(xy, width, height):return [round(xy[0]/(width-1), 6), round(xy[1]/(height-1), 6)]

COLORS = {'box':(255, 48, 48), 'trace':(40, 220, 90), 'point':(255, 214, 0)}
# How the elements are drawn. A video VAE compresses 16x-32x in space and keeps more of a
# filled area than of a mark a few pixels wide (measured in docs/SUBTASKS.md 7), so 'area'
# draws the target as its box, translucent with a solid rim, the trace as a wide stroke and
# the point as a filled disc with a dark rim; its sizes are percent of the frame's short side.
# 'mask' is 'area' with the target's SAM3 mask, the object's exact outline, in place of its
# box. 'line' is the first version's look: box outline, thin trace, ring with a cross.
STYLES = {'area':{'target':'box', 'fill':0.5, 'rim':0.6, 'trace':2.4, 'point':3.2}, 'line':None}
STYLES['mask'] = dict(STYLES['area'], target='mask')


def route(track, steps=4):
    """The xy a trace is drawn through: a Catmull-Rom curve through its path (through its
    points as measured, for a steer.json written before paths)."""
    points = [tuple(p['xy']) for p in track.get('path') or track['points']]
    if len(points)<3:return points
    p = np.asarray(points, float); padded = np.vstack([2*p[0]-p[1], p, 2*p[-1]-p[-2]]); curve = []
    for at in range(len(p)-1):
        a, b, c, d = padded[at:at+4]
        for t in np.arange(steps)/steps:curve.append(0.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return [(float(x), float(y)) for x, y in curve]+[points[-1]]


def draw_lines(image, report, kinds):
    canvas = image.copy(); pen = ImageDraw.Draw(canvas); width = max(3, image.width//320)
    if 'box' in kinds and report['box'].get('status')=='ok':
        pen.rectangle(report['box']['xyxy'], outline=COLORS['box'], width=width)
    if 'trace' in kinds and report['trace'].get('status')=='ok':
        for trace in report['trace']['tracks']:
            points = route(trace)
            pen.line(points, fill=COLORS['trace'], width=width, joint='curve')
            r = 2*width; x, y = points[0]; pen.ellipse((x-r, y-r, x+r, y+r), outline=COLORS['trace'], width=width)
            (x0, y0), (x1, y1) = points[-2], points[-1]; angle = math.atan2(y1-y0, x1-x0); size = 5*width
            pen.polygon([(x1, y1), (x1-size*math.cos(angle-0.45), y1-size*math.sin(angle-0.45)),
                         (x1-size*math.cos(angle+0.45), y1-size*math.sin(angle+0.45))], fill=COLORS['trace'])
    if 'point' in kinds and report['point'].get('status')=='ok':
        x, y = report['point']['xy']; r = 3*width
        pen.ellipse((x-r, y-r, x+r, y+r), outline=COLORS['point'], width=width)
        pen.line((x-r, y, x+r, y), fill=COLORS['point'], width=max(2, width//2)); pen.line((x, y-r, x, y+r), fill=COLORS['point'], width=max(2, width//2))
    return canvas


def matte(size, paint, oversample=2):
    """Antialiased coverage (mode L) of what paint(pen, k) draws at k times the frame's size."""
    layer = Image.new('L', (size[0]*oversample, size[1]*oversample), 0); paint(ImageDraw.Draw(layer), oversample)
    return layer.reduce(oversample)


def disc(pen, xy, radius):pen.ellipse((xy[0]-radius, xy[1]-radius, xy[0]+radius, xy[1]+radius), fill=255)


def stroke(pen, points, width):
    """A trace: a round stroke from a disc at its first point to an arrowhead at its last.
    An effector that barely moved gets no arrowhead (its direction would be noise)."""
    tip = points[-1]; length = 2.6*width; body = list(points[:-1])
    while len(body)>1 and math.dist(body[-1], tip)<length:body.pop()     # the stroke ends in the arrowhead's base
    reach = math.dist(body[-1], tip)
    if reach<width/2:body.append(tip)
    else:
        ux, uy = (tip[0]-body[-1][0])/reach, (tip[1]-body[-1][1])/reach
        base = (tip[0]-length*ux, tip[1]-length*uy); half = 1.5*width
        pen.polygon([tip, (base[0]-half*uy, base[1]+half*ux), (base[0]+half*uy, base[1]-half*ux)], fill=255)
        if reach>length:body.append(base)
    if len(body)>1:pen.line(body, fill=255, width=max(1, round(width)), joint='curve')
    for xy in body:disc(pen, xy, width/2)
    disc(pen, points[0], 1.15*width)


def draw(image, report, kinds, mask=None, style='area', scale=1.0):
    """The frame with those of `kinds` that are ok drawn on it. mask: the target's HxW mask
    (style mask; without one the target's box is filled, as in area). scale multiplies the
    sizes of area and mask."""
    sizes = STYLES[style]
    if sizes is None:return draw_lines(image, report, kinds)
    canvas = image.convert('RGB'); unit = scale*min(canvas.size)/100
    at = lambda xy, k:(k*xy[0], k*xy[1])
    if 'box' in kinds and report['box'].get('status')=='ok':
        if sizes['target']=='mask' and mask is not None:region = Image.fromarray(np.asarray(mask, bool).astype(np.uint8)*255)
        else:
            region = Image.new('L', canvas.size, 0); ImageDraw.Draw(region).rectangle(report['box']['xyxy'], fill=255)
        inside = region
        for _ in range(max(1, round(sizes['rim']*unit))):inside = inside.filter(ImageFilter.MinFilter(3))
        canvas.paste(COLORS['box'], mask=inside.point(lambda value:round(value*sizes['fill'])))
        canvas.paste(COLORS['box'], mask=ImageChops.subtract(region, inside))
    if 'trace' in kinds and report['trace'].get('status')=='ok':
        width = sizes['trace']*unit; tracks = [route(trace) for trace in report['trace']['tracks']]
        canvas.paste(COLORS['trace'], mask=matte(canvas.size, lambda pen, k:[stroke(pen, [at(xy, k) for xy in points], k*width) for points in tracks]))
        # A white core marks where each trace starts.
        canvas.paste((255, 255, 255), mask=matte(canvas.size, lambda pen, k:[disc(pen, at(points[0], k), 0.6*k*width) for points in tracks]))
    if 'point' in kinds and report['point'].get('status')=='ok':
        xy = report['point']['xy']; radius = sizes['point']*unit
        for color, part in (((0, 0, 0), 1.0), (COLORS['point'], 0.78)):
            canvas.paste(color, mask=matte(canvas.size, lambda pen, k:disc(pen, at(xy, k), part*k*radius)))
    return canvas

