"""Typeset the two-page research brief after generating the plot files."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from pathlib import Path
for style in ('Regular','Bold','Black','Italic'):
    pdfmetrics.registerFont(TTFont(style,'/usr/share/fonts/truetype/lato/Lato-'+style+'.ttf'))
import json
root=Path('depth_results')
pilot=Path('detector_results/preview_51')
stats=json.loads((pilot/'diagnostics.json').read_text())
depth=json.loads((root/'summary.json').read_text())
assert depth['exploratory_aspect']['under_5']['loss_over_1cm']==1077
assert abs(depth['bias_deg']['1']['paired_delta_cm_p05_p50_p95'][1]+.2754)<.0001
assert stats['shared']['count']==127
assert stats['views']['pitch_pad']['pairs']==130
assert all(abs(r['ap40']-5.02544)<.00001 for r in json.loads((pilot/'pitch_pad.json').read_text())['conditions'])

c=Canvas('rotation_matters_research_note.pdf',pagesize=A4)
w,h=A4
c.setTitle('Camera pitch uncertainty in 3D heading compensation')
c.setAuthor('Hitesh Kumar')
ink='#112c3d'
gray='#49606d'
teal='#00786f'
def put(y,t,size=11,color=ink,face='Regular',x=43):
    c.setFillColor(HexColor(color))
    c.setFont(face,size)
    c.drawString(x,h-y,t)
    assert x+pdfmetrics.stringWidth(t,face,size)<w-22,(t,x)
def paragraph(y,t,size=11,lead=15):
    for line in simpleSplit(t,'Regular',size,w-86):
        put(y,line,size)
        y+=lead
    return y
def rule(y):
    c.setStrokeColor(HexColor('#ccd8da'))
    c.setLineWidth(.6)
    c.line(43,h-y,w-43,h-y)
def heading(page,title):
    put(38,'HITESH KUMAR      /      INDEPENDENT RESEARCH NOTE',9,teal,'Black')
    put(38,'KITTI OBJECT     •     '+str(page)+' / 2',9,gray,'Bold',458)
    rule(49)
    put(83,title,23,ink,'Black')
def footer(links):
    rule(787)
    x=43
    for label,url in links:
        put(807,label,9,teal,'Bold',x)
        length=pdfmetrics.stringWidth(label,'Bold',9)
        c.linkURL(url,(x,h-811,x+length,h-799),relative=0)
        x+=length+23
    c.showPage()
def figure(y,name,aspect):
    width=w-28
    height=width*aspect
    c.drawImage(str(root/name),14,h-y-height,width,height)
    return y+height

heading(1,'How much does a 1° pitch error matter?')
paragraph(110,'I tested the heading compensation in Rotation Matters under a simulated +3° camera pitch. For 7,874 KITTI Moderate car annotations, I held size and source yaw fixed and moved each box along its viewing ray until 3D intersection over union (IoU) reached 0.70.')
put(178,'A +1° bias reduced the depth allowance by a median of 2.75 mm.',13.6,teal,'Black')
paragraph(199,'The median allowable depth error at exact pitch was 38.61 cm. I measured the loss within each annotation. With 40 cm of error imposed on every box, 3,590 cleared 0.70 IoU at exact pitch and 3,518 cleared it with +1° bias. The next page tests a trained detector separately.')
figure(245,'depth_tolerance.png',8.1/11.8)
put(653,'Which views account for the larger changes?',14,ink,'Black')
y=paragraph(675,'Among 1,080 annotations that lost over 1 cm of depth tolerance, 1,077 were viewed within 5° of the car’s length axis. Median losses were 1.52 cm in this group and 0.25 cm elsewhere. The difference had the same direction in all 15 drives with at least ten observations in each group. I chose the 5° split after inspecting the data.')
assert y < 786
y=paragraph(y+3,'Equation 4 applies pitch before object yaw in this implementation. With pitch applied in the camera frame instead, the median losses were 1.08 and 0.56 cm. I would ask the authors which axes and yaw definition they used in the implementation.')
assert y < 786
footer([('Moon, Bae & Im  /  Rotation Matters (2023)','https://arxiv.org/html/2310.05366v1'),('KITTI  /  3D detection protocol','https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d'),('MonoDLE  /  Validation split','https://github.com/xinzhuma/monodle/blob/main/data/KITTI/ImageSets/val.txt')])

heading(2,'What changed on real MonoDLE predictions?')
paragraph(109,'I ran the public MonoDLE checkpoint on 51 compressed frames from one KITTI training drive. For the +3° view, I fixed images, predicted centers, sizes, yaw and scores. Only the pitch supplied to Equation 4 changed. These pilot results cannot estimate held-out performance.')
put(175,'Enlarging the crop changed depth before any tilt was applied.',13.6,teal,'Black')
paragraph(195,'I compared the same 940 × 282 pixels enlarged to the network input and placed at native scale on a black canvas. All four crop conditions used the same 133 eligible annotations.')
def row(y,values,head=False):
    for i,(x,t) in enumerate(zip([43,270,367,476],values)):
        put(y,t,10.2,teal if head else ink,'Bold' if head or i==0 else 'Regular',x)
row(239,['Image condition','2D pairs / GT','Depth error','3D AP40'],True)
rule(246)
for i,(view,label) in enumerate([('native','Original frame'),('crop','Level, enlarged'),('pitch','Tilted, enlarged'),('crop_pad','Level, native scale'),('pitch_pad','Tilted, native scale')]):
    payload=json.loads((pilot/(view+'.json')).read_text())
    ap=next(r['ap40'] for r in payload['conditions'] if r['supplied_pitch_deg']==(3 if view.startswith('pitch') else 0))
    error=stats['shared']['signed_depth_error_m_p10_p50_p90'][view][1]
    row(261+i*16,[label,f"{payload['paired_cars']} / {payload['targets']}",f"{error:+.2f} m".replace('-','−'),f"{ap:.2f}"])
rule(332)
paragraph(347,'Depth error is the median signed error for 127 annotations paired in every view. AP40 uses all detections and fresh 3D matches at IoU > 0.70. Tilted rows use exact pitch. The original frame has a larger eligible set.',9.4,12.3)
c.drawImage(str(pilot/'pilot_effects.png'),12,h-382-222,571,222)
put(621,'No matched pair crossed 0.70 as the supplied pitch varied.',13.6,teal,'Black')
y=paragraph(642,'At native scale, tilted AP40 stayed at 5.03 across ten biases from −3° to +2°. Among 130 fixed 2D pairs, the median change in 3D IoU at +1° was −0.00065. At exact pitch, 30 pairs cleared 0.70. Substituting label centers raised that count to 130. This diagnostic uses ground truth and excludes unmatched cars.',10.8,14.6)
y=paragraph(y+5,'The matched views spanned 12.4° to 32.7° from the car’s length axis. None tested the under-5° group from page one. The next test should cover multiple held-out drives at native scale. The public checkpoint and padded views differ from the original paper’s crop-trained setup.',10.8,14.6)
assert y<786
footer([('Ma et al.  /  MonoDLE release','https://github.com/xinzhuma/monodle'),('KITTI  /  Raw sequences','https://www.cvlibs.net/datasets/kitti/raw_data.php'),('Moon, Bae & Im  /  Equation 4','https://arxiv.org/html/2310.05366v1')])
c.save()
