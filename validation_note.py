"""Typeset the held-out research note using generated tables and plots."""
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from heldout_figure import OUT, load, summary


for face in ("Regular", "Bold", "Black"):
    pdfmetrics.registerFont(TTFont(face, f"/usr/share/fonts/truetype/lato/Lato-{face}.ttf"))

PAPER = "https://arxiv.org/html/2310.05366v1"
MODEL = "https://github.com/xinzhuma/monodle"
EVAL = MODEL + "/blob/main/lib/datasets/kitti/kitti_eval_python/eval.py"
KITTI = "https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d"
INK, GRAY, TEAL = "#112c3d", "#49606d", "#00786f"
W, H = A4
pdf = Canvas("rotation_matters_heldout.pdf", pagesize=A4)
pdf.setTitle("Camera pitch uncertainty in monocular 3D detection")
pdf.setAuthor("Hitesh Kumar")


def text(y, content, size=10.5, face="Regular", color=INK, x=40):
    pdf.setFillColor(HexColor(color))
    pdf.setFont(face, size)
    pdf.drawString(x, H-y, content)
    assert x + pdfmetrics.stringWidth(content, face, size) < W - 20, content


def paragraph(y, content, size=10.5, lead=14.1, color=INK):
    for line in simpleSplit(content, "Regular", size, W-80):
        text(y, line, size, color=color)
        y += lead
    return y


def rule(y):
    pdf.setStrokeColor(HexColor("#cddddd"))
    pdf.setLineWidth(.6)
    pdf.line(40, H-y, W-40, H-y)


def title(page, name):
    text(36, "HITESH KUMAR      /      INDEPENDENT RESEARCH NOTE", 9, "Black", TEAL)
    text(36, f"KITTI OBJECT     •     {page} / 2", 9, "Bold", GRAY, 461)
    rule(46)
    text(79, name, 22, "Black")


def finish(links):
    rule(788)
    x=40
    for label, uri in links:
        text(808, label, 8.8, "Bold", TEAL, x)
        dx = pdfmetrics.stringWidth(label, "Bold", 8.8)
        pdf.linkURL(uri, (x,H-811,x+dx,H-800), relative=0)
        x += dx+26
    pdf.showPage()


def table(y, xs, rows):
    for i,row in enumerate(rows):
        for j,(x,col) in enumerate(zip(xs,row)):
            face="Bold" if not i or not j else "Regular"
            text(y,col,10,face,TEAL if not i else INK,x)
            if j+1 < len(xs):
                assert x + pdfmetrics.stringWidth(col,face,10) + 3 < xs[j+1]
        if not i:
            rule(y+6)
        y+=18
    rule(y-11)
    return y


def delta(x):
    if abs(x)<.0005:
        return "0.000"
    return f"{x:+.3f}".replace("-","−")


def main():
    title(1, "How sensitive is 3D detection to pitch bias?")
    y=paragraph(103, "I tested the heading compensation in Rotation Matters (Moon, Bae and Im, 2023). I simulated a +3° pitch rotation, ran the public MonoDLE checkpoint, then varied only the pitch used to rotate the predicted box corners. The image, score, center, size and predicted yaw stayed fixed.")
    assert y < 163
    text(163, "At ±1°, AP40 changed by less than 0.08 points in both samples", 13.5, "Black", TEAL)
    y=paragraph(183, "I selected KITTI validation drive 0014 for its many front and rear views. I also sampled up to four frames from each of 45 validation drives. The samples share four frames. Each uses a common 940 × 282 image region padded to preserve scale. The original paper used crop-trained models.")
    assert y < 239
    results=[["Sample", "Frames", "2D pairs / GT", "AP at +3°", "Δ at −1°", "Δ at +1°"]]
    for group, name in (("drive14","Drive 0014"),("spread","Across drives")):
        r=load(group,"pitch_pad")
        vals={v["supplied_pitch_deg"]:v for v in r["conditions"]}
        results.append([name,str(r["images"]),f'{r["paired_cars"]} / {r["targets"]}',
                        f'{vals[3]["ap40"]:.3f}',delta(vals[2]["change_pp"]),delta(vals[4]["change_pp"])])
    table(241,[40,151,215,320,405,486],results)
    y=paragraph(305, "Moderate Car 3D AP40 at IoU > 0.70. Changes are percentage points relative to correct pitch. AP rematches detections at each setting. The diagnostic pairs use unique 2D matches at IoU ≥ 0.50.",9.4,12.4,GRAY)
    assert y < 343
    text(351, "Do views along the car’s length show a larger effect?", 13.5, "Black")
    y=paragraph(371, "In a separate test on 7,874 validation annotations, I imposed depth errors along each viewing ray. A +1° bias reduced allowable depth error at 0.70 IoU by a median of 2.75 mm. Of the 1,080 losses over 1 cm, 1,077 were within 5° of front or rear. I chose that split after inspecting the geometry.")
    assert y < 426
    pdf.drawImage(str(OUT/"comparison.png"), 9, H-420-249, 577, 249)
    y=paragraph(686, "That separation was inconsistent on detector outputs. Each sample lost one pair at +1° with the two-decimal export. Both crossings disappeared at full 3D precision. The under-5° group had 224 pairs on drive 0014 and only 17 across drives.")
    y=paragraph(y+4, "The 95% interval for the +1° AP change across drives was −0.464 to +0.184 points from 1,000 paired drive resamples. Drive 0014 contains repeated views of the same cars. Neither sample estimates full KITTI performance or a real mounting tolerance.",10.1,13.5,GRAY)
    assert y < 789, y
    finish([("Moon, Bae & Im  /  Rotation Matters",PAPER),("Ma et al.  /  MonoDLE",MODEL),("KITTI  /  Protocol",KITTI)])
    title(2, "Why did AP rise after losing a match?")
    y=paragraph(103, "On the 45-drive sample, the number of true positives fell from 26 to 25 at +1° bias. AP40 rose from 7.150 to 7.226. I traced the difference to a single threshold crossing and the way the MonoDLE evaluator chooses score cutoffs.")
    assert y < 157
    pdf.drawImage(str(OUT/"spread/example.png"),18,H-149-268,559,268)
    text(433,"One car crosses only after prediction rounding",13.5,"Black",TEAL)
    table(458,[40,228,351,463],[
        ["Box geometry","Exact pitch IoU","+1° bias IoU","Crossing"],
        ["Two-decimal export","0.701504","0.699421","Yes"],
        ["Full decoder precision","0.703211","0.700863","No"]])
    y=paragraph(522,"With the exported boxes, the final sampled detection score cutoff rose from 1.05 to 1.88. The other nine cutoffs stayed fixed. The last interpolated precision increased from 0.1548 to 0.1852. Holding the original cutoffs fixed as a diagnostic gave a −0.015 point change. Reselecting them added 0.091 points.")
    y=paragraph(y+5,"With unrounded 3D geometry and the same scores and 2D boxes, the AP change was −0.016 points. A different prediction fell below 0.70 against an ignored, occluded car. It became a false positive. Both precision settings used the same trained network and the same images.")
    assert y < 660, y
    text(662,"A question for the authors",13.5,"Black")
    y=paragraph(683,"I interpreted Equation 4 with KITTI length along local x and applied pitch before predicted yaw. The reference box uses camera pitch after the annotated yaw. How were the local axes and rotation order defined in the original implementation, and how were tilted boxes scored?")
    y=paragraph(y+5,"I checked the AP calculations against MonoDLE’s matching and cutoff functions with identical overlap matrices. A separate intersection algorithm checked the 3D overlap calculations.",9.9,13,GRAY)
    assert y < 789, y
    finish([("MonoDLE  /  Evaluation code",EVAL),("MonoDLE  /  Validation split",MODEL+"/blob/main/data/KITTI/ImageSets/val.txt"),("Rotation Matters  /  Eq. 4",PAPER)])
    pdf.save()


if __name__=="__main__":
    main()
