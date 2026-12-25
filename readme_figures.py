"""Render the README figures from the KITTI inputs and held-out detections.

Run from the project root after following HELDOUT_REPRODUCTION.md.
Requires Pycairo, Pillow and Lato in addition to the analysis dependencies.
The published GIF uses an optional ImageMagick compression pass:
    convert docs/figures/threshold.gif -coalesce -layers Optimize /tmp/pitch-small.gif
    mv /tmp/pitch-small.gif docs/figures/threshold.gif
"""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cairo
import cv2
import numpy as np
from PIL import Image

from centered_iou import oriented_iou
from detection_eval import box_pairs, fixed_pairs
from detector_study import frames_from_cache, read_p2, render_view
from geometry import PITCH, SIGNS, rotation
from heldout import INPUT, OUT, PRED, directory, get_image, selections
from kitti_audit import car_geometry, pixel_coordinates

DEST = Path("docs/figures")
NAVY, WHITE, MINT, GOLD = "091925", "F2F8FA", "58F4C2", "FFBB61"
MUTED, GRID = "A8BFCE", "274050"


def rgb(color):
    return tuple(n / 255 for n in bytes.fromhex(color))


def ink(c, color, alpha=1):
    c.set_source_rgba(*rgb(color), alpha)


def label(c, x, y, s, size, color=WHITE, align=0, bold=True):
    c.select_font_face("Lato", cairo.FONT_SLANT_NORMAL,
                       cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
    ink(c, color)
    c.move_to(x - c.text_extents(s)[4]*align, y)
    c.show_text(s)
    c.new_path()


def line(c, points, color, width, alpha=1):
    ink(c, color, alpha)
    c.set_line_width(width)
    c.move_to(*points[0])
    for p in points[1:]:
        c.line_to(*p)
    c.stroke()


def dot(c, x, y, radius, color):
    ink(c, color)
    c.arc(x, y, radius, 0, 2*np.pi)
    c.fill()


def canvas(w, h, scale=2):
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, w*scale, h*scale)
    c = cairo.Context(surface)
    c.scale(scale, scale)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    ink(c, NAVY)
    c.paint()
    return surface, c


def prediction(name, raw=False):
    row = next(r for r in selections("spread") if r["object_id"] == name)
    return frames_from_cache(INPUT, PRED/"pitch_pad", [row], "pitch_pad", raw)[0]


def street():
    # Display the valid window with the same projection shift applied to the boxes.
    name = "004708"
    frame = prediction(name)
    with ZipFile(INPUT / "data_object_calib.zip") as cal:
        p2 = read_p2(cal, name)
    archive = INPUT / "data_object_image_2.zip"
    if archive.is_file():
        with ZipFile(archive) as images:
            original = get_image(name, directory(), images)
    else:
        original = get_image(name, directory())
    image, p = render_view(original, p2, "pitch")
    surface, c = canvas(940, 326)
    photo = cairo.ImageSurface.create_from_png(BytesIO(cv2.imencode(".png", image)[1].tobytes()))
    c.set_source_surface(photo)
    c.paint()
    gradient = cairo.LinearGradient(0, 0, 0, 282)
    for y, opacity in ((0,.62),(.36,.08),(.75,0),(1,.5)):
        gradient.add_color_stop_rgba(y,*rgb(NAVY),opacity)
    c.set_source(gradient)
    c.rectangle(0,0,940,282)
    c.fill()

    half, centers, bases = car_geometry(frame.pred)
    locations = {0:(817,51), 1:(164,48), 2:(610,41), 4:(299,37), 6:(433,56)}
    chosen = [int(k % len(frame.pred)) for k in fixed_pairs([frame], box_pairs([frame]))]
    assert set(chosen) == set(locations)
    camera = -np.linalg.solve(p[:,:3], p[:,3])
    for j in sorted(chosen, key=lambda j: -centers[j,2]):
        basis = bases[j] @ rotation("x", PITCH)
        corners = (SIGNS * half[j]) @ basis.T + centers[j]
        uv = pixel_coordinates(corners @ p[:,:3].T + p[:,3])
        # Face visibility follows the position of the optical center in object space.
        eye = (camera-centers[j]) @ basis
        edges = set()
        for axis in range(3):
            if abs(eye[axis]) <= half[j,axis]:
                continue
            face = np.where(SIGNS[:,axis] == np.sign(eye[axis]))[0]
            center = uv[face].mean(axis=0)
            angles = np.arctan2(*(uv[face]-center).T[::-1])
            ring = face[np.argsort(angles)]
            for a,b in zip(ring, np.roll(ring,1)):
                edges.add(tuple(sorted((a,b))))
            ink(c,MINT,.26 if axis==1 else .11)
            for point in uv[ring]:
                c.line_to(*point)
            c.close_path()
            c.fill()
        for a,b in zip(*np.where(np.triu((SIGNS[:,None]!=SIGNS).sum(2)==1))):
            if (a,b) not in edges:
                c.set_dash([3,3])
                line(c,uv[[a,b]],MINT,1.1,.78)
                c.set_dash([])
        for color,weight,opacity in [(NAVY,3.7,.68),(MINT,1.9,1)]:
            for a,b in edges:
                line(c,uv[[a,b]],color,weight,opacity)
        x,y = locations[j]
        top = uv[SIGNS[:,1]<0].mean(axis=0)
        path = [(x,y+11),(x,y+20),top]
        line(c,path,NAVY,2.9,.65)
        line(c,path,WHITE,1.15)
        dot(c,*top,3.6,NAVY)
        dot(c,*top,2.35,WHITE)
        ink(c,NAVY,.95)
        c.rectangle(x-36,y-13,72,26)
        c.fill()
        label(c,x,y+5,f"{centers[j,2]:.1f} m",16,MINT,.5)
    # Lower legend leaves the full road image unobstructed.
    line(c,[(22,303),(28,299),(34,303),(28,307),(22,303),(22,310),(28,314),(34,310),(34,303)],MINT,1.5)
    line(c,[(28,307),(28,314)],MINT,1.5)
    label(c,45,310,"MonoDLE",17)
    label(c,138,310,"Predicted 3D boxes and depth",16,MUTED,bold=False)
    label(c,916,310,"KITTI  004708     /     +3° pitch",16,WHITE,1)
    surface.write_to_png(str(DEST/"street.png"))


def overlaps(case, angles, raw):
    f = prediction(case["object_id"], raw)
    a, x, u = car_geometry(f.gt[[case["car_van_index"]]])
    b, y, v = car_geometry(f.pred[[case["prediction_index"]]])
    def tiled(arr):
        return np.repeat(arr,len(angles),axis=0)
    est = v @ np.array([rotation("x", PITCH + degree) for degree in angles])
    result = oriented_iou(tiled(a), tiled(f.pose @ u), tiled(b), est, tiled(y-x))
    key = "iou_unrounded_3d" if raw else "iou"
    for bias, score in case["sweep"].items():
        i = np.argmin(abs(angles-float(bias)))
        np.testing.assert_allclose(result[i],score[key],atol=1e-10,rtol=0)
    return result


def chart():
    case = json.loads((OUT/"spread/case.json").read_text())
    assert case["object_id"]=="000335"
    angles = np.arange(-60,41)/20
    full, rounded = [overlaps(case,angles,raw) for raw in (True,False)]
    xx = np.linspace(96,605,len(angles))
    def yy(value):
        return 299 - (value-.696)*21000

    def draw(i):
        surface,c = canvas(960,376)
        label(c,31,39,"3D IoU before and after rounding",24)
        label(c,925,38,"KITTI  000335",16,MUTED,1)
        line(c,[(32,59),(928,59)],GRID,1)
        for tick in (.696,.698,.700,.702,.704,.706):
            y = yy(tick)
            if tick==.7:
                c.set_dash([5,5])
            line(c,[(xx[0],y),(xx[-1],y)],WHITE if tick==.7 else GRID,1.1,.8)
            c.set_dash([])
            label(c,79,y+6,f"{tick:.3f}",16,WHITE if tick==.7 else MUTED,1)
        for j in range(0,len(angles),20):
            label(c,xx[j],327,f"{angles[j]:.0f}°".replace("-","−"),17,MUTED,.5)
        label(c,(xx[0]+xx[-1])/2,357,"Pitch bias",17,WHITE,.5)
        line(c,[(xx[i],86),(xx[i],300)],WHITE,1.4,.54)
        for values,color in ((full,MINT),(rounded,GOLD)):
            line(c,list(zip(xx,yy(values))),color,3.1)
            dot(c,xx[i],yy(values[i]),7.7,NAVY)
            dot(c,xx[i],yy(values[i]),5.1,color)
        line(c,[(644,83),(644,349)],GRID,1.4)
        label(c,679,104,"Pitch bias",19,MUTED)
        value = f"{angles[i]:+.2f}°".replace("-","−") if angles[i] else "0.00°"
        label(c,926,106,value,26,WHITE,1)
        for y,values,color,legend in ((152,full,MINT,"Full precision"),(242,rounded,GOLD,"Two decimals")):
            dot(c,685,y-5,5,color)
            label(c,699,y,legend,18,color)
            label(c,678,y+37,f"{values[i]:.5f}",31)
            label(c,926,y+34,"PASS" if values[i]>.7 else "MISS",17,color,1)
        line(c,[(679,308),(926,308)],GRID,1.3)
        label(c,679,340,"Match if 3D IoU > 0.70",17,MUTED)
        image = Image.frombytes("RGB",(1920,752),bytes(surface.get_data()),"raw","BGRX",0,1)
        return image.resize((1200,470),Image.LANCZOS)

    # Start and hold at the key comparison. All intermediate frames use
    # exact box intersections, independent of the ten-point AP sweep.
    still = 80
    first = draw(still)
    first.save(DEST/"threshold.png")
    palette = first.quantize(160)
    frames, times = [], []
    previous = None
    for i in list(range(80,100,2))+list(range(100,0,-2))+list(range(0,80,2)):
        frame = draw(i).quantize(palette=palette,dither=0)
        # Use the same palette throughout. Leave unchanged pixels transparent
        # so that only the graph cursor and readouts need to be transferred.
        values = np.asarray(frame).copy()
        assert values.max() < 255
        if previous is not None:
            delta = np.where(values == previous, 255, values).astype("uint8")
            frame = Image.fromarray(delta, "P")
            frame.putpalette(palette.getpalette())
        previous = values
        frames.append(frame)
        times.append({0:650,60:850,80:1700,100:750}.get(i,60))
    frames[0].save(DEST/"threshold.gif",save_all=True,append_images=frames[1:],
                   optimize=False,loop=0,duration=times,disposal=1,transparency=255)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    street()
    chart()
