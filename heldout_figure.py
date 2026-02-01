"""Render the prespecified validation example, subgroup plots and AP comparisons."""
import argparse
import csv
import json
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from audit_figures import INK, GRAY, TEAL, ORANGE, MINT, GOLD, draw_box
from detector_study import render_view, read_p2, frames_from_cache
from geometry import PITCH, BIASES, SIGNS, rotation
from heldout import OUT, PRED, INPUT, get_image, directory, selections
from kitti_audit import car_geometry, pixel_coordinates

TITLES = {"drive14":"Drive 0014", "spread":"Across 45 drives"}
CLASSES = ["under_5", "at_least_5"]


def load(group, name):
    return json.loads((OUT / group / (name + ".json")).read_text())


def summary(group, bias, center="model", prec="export"):
    with (OUT / group / "aspect_summary.csv").open() as f:
        return {r["aspect_group"]: r for r in csv.DictReader(f)
                if r["center"] == center and r["precision"] == prec and float(r["bias_deg"]) == bias}


def clean(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="y", color="#d8e3e7", linewidth=.7)


def case_plot(group, data=INPUT):
    case = load(group, "case")
    name = case["object_id"]
    row = next(r for r in selections(group) if r["object_id"] == name)
    with ZipFile(data / "data_object_calib.zip") as cal:
        p2 = read_p2(cal, name)
    archive = data / "data_object_image_2.zip"
    if archive.exists():
        with ZipFile(archive) as images:
            orig = get_image(name, directory(), images)
    else:
        orig = get_image(name, directory())
    image, p = render_view(orig, p2, "pitch_pad")
    frame = frames_from_cache(data, PRED / "pitch_pad", [row], "pitch_pad")[0]
    def corners(label, is_gt):
        half, center, yaw = car_geometry(label[None])
        basis = frame.pose @ yaw[0] if is_gt else yaw[0] @ rotation("x", PITCH)
        points = (SIGNS * half[0]) @ basis.T + center
        return pixel_coordinates(points @ p[:, :3].T + p[:, 3])
    gt = corners(frame.gt[case["car_van_index"]], True)
    det = corners(frame.pred[case["prediction_index"]], False)
    fig = plt.figure(figsize=(11.8, 5.65))
    left = fig.add_axes([.04,.24,.415,.57])
    right = fig.add_axes([.571,.25,.39,.525])
    name_tag = f"{TITLES[group]}    /    Object {name}    /    Label line {case['label_line']}    /    Aspect {case['aspect_deg']:.1f}°"
    fig.text(.04,.918,name_tag,weight="bold",color=INK,size=16)
    left.imshow(image[:,:,::-1])
    points = np.vstack([gt, det])
    x,y = (points.min(axis=0) + points.max(axis=0)) / 2
    span = max(np.ptp(points[:,0]), 1.53*np.ptp(points[:,1]), 50)*.74
    left.set_xlim(x-span,x+span)
    left.set_ylim(y+span/1.53,y-span/1.53)
    draw_box(left, gt, MINT, 1.7)
    draw_box(left, det, GOLD, 1.35, "dashed")
    left.set_axis_off()
    fig.text(.04,.176,"Solid green     Transformed label",color=TEAL,weight="bold",size=10)
    fig.text(.04,.133,"Dashed gold    Prediction at exact pitch",color=ORANGE,weight="bold",size=10)
    clean(right)
    right.set_title("One detection across all ten settings",loc="left",pad=13,weight="bold",size=12)
    right.axhline(.7, color=GRAY, ls="--", lw=1)
    for metric,color,label in [("iou",TEAL,"Two-decimal export"),("iou_unrounded_3d",ORANGE,"Full 3D precision")]:
        right.plot(BIASES,[case["sweep"][str(b)][metric] for b in BIASES],color=color,
                   marker="o", lw=1.8,ms=4,label=label)
    right.set_xticks(range(-3,3))
    right.set_xlabel("Supplied pitch minus true pitch (°)")
    right.set_ylabel("3D IoU")
    right.ticklabel_format(axis="y",style="plain",useOffset=False)
    right.legend(loc="best",frameon=True,facecolor="white",edgecolor="white",fontsize=9)
    fig.text(.04,.042,"Selection rule     Closest to 0.70 at exact pitch among +1° crossings, or among all fixed pairs if none crossed.",color=GRAY,size=10)
    fig.savefig(OUT / group / "example.png",dpi=165)
    plt.close(fig)


def comparisons():
    fig = plt.figure(figsize=(11.8,5.1))
    left = fig.add_axes([.087,.24,.366,.56])
    right = fig.add_axes([.585,.24,.38,.56])
    clean(left)
    clean(right)
    left.set_title("Allowance lost at +1° bias",loc="left",pad=18,size=14,weight="bold")
    right.set_title("Change in detected-box overlap",loc="left",pad=18,size=14,weight="bold")
    maxima = [0.,0.]
    for i, group in enumerate(("drive14", "spread")):
        results = summary(group,1)
        for j,(key,color,label) in enumerate(zip(CLASSES,(TEAL,ORANGE),("Under 5°","5° and above"))):
            rec = results[key]
            x = i + (j - .5) * .345
            a = float(rec["paired_median_geometry_loss_plus1_mm"])
            b = float(rec["median_abs_delta"])*1000
            for k,(ax,value) in enumerate(((left,a),(right,b))):
                maxima[k] = max(maxima[k], value)
                ax.bar(x,value,width=.31,color=color,label=label if i == 0 else None)
                ax.annotate(f"{value:.2f}",(x,value),xytext=(0,6),textcoords="offset points",
                            ha="center",color=color,weight="bold",fontsize=10)
    for ax,v in zip((left,right),maxima):
        ax.set_ylim(0,max(v*1.26,.001))
        ax.set_xticks([0,1])
        ax.set_xticklabels(["Drive 0014","Across 45 drives"])
        ax.set_xlim(-.48,1.48)
    left.set_ylabel("Median depth tolerance lost (mm)")
    right.set_ylabel("Median absolute IoU change (× 1,000)")
    fig.legend(*left.get_legend_handles_labels(),ncol=2,loc="upper right",bbox_to_anchor=(.973,.993),frameon=False)
    fig.text(.087,.118,"Controlled geometry with annotated size and yaw.",color=GRAY,size=10)
    fig.text(.585,.118,"Predicted center, size and yaw held fixed.",color=GRAY,size=10)
    fig.text(.087,.038,"The two panels use the same matched annotations within each sample. Each sample has its own scale of error and mix of views.",color=GRAY,size=9.5)
    fig.savefig(OUT / "comparison.png",dpi=185)
    fig.savefig(OUT / "comparison.pdf")
    plt.close(fig)


def plot_bias():
    fig = plt.figure(figsize=(11.8,5.3))
    for i,group in enumerate(("drive14","spread")):
        ax=fig.add_axes([.086+i*.49,.254,.38,.539])
        clean(ax)
        ax.set_title(TITLES[group],loc="left",size=14,pad=14,weight="bold")
        a = load(group,"pitch_pad")["conditions"]
        b = load(group,"unrounded_3d")["pitch_pad"]["conditions"]
        if "change_95pct_interval_pp" in a[0]:
            low, high = np.array([r["change_95pct_interval_pp"] for r in a]).T
            ax.fill_between(BIASES,low,high,color="#c9e7e2",alpha=.68)
        ax.axhline(0,color=GRAY,ls="--",lw=.8)
        for seq,color,label,marker in [(a,TEAL,"Two-decimal export","o"),(b,ORANGE,"Full 3D precision","x")]:
            ax.plot(BIASES,[r["change_pp"] for r in seq],lw=1.7,marker=marker,color=color,ms=5,label=label)
        ax.set_xticks(range(-3,3))
        ax.set_xlabel("Supplied pitch minus true pitch (°)")
        ax.set_ylabel("AP40 change (percentage points)")
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc="upper right",bbox_to_anchor=(.97,.985),frameon=False)
    fig.text(.086,.074,"Reference is +3° supplied pitch on a +3° image. Shading, where visible, gives the 95% paired drive bootstrap interval for the rounded export.",color=GRAY,size=9.7)
    fig.savefig(OUT / "ap_sweep.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=list(TITLES))
    args=parser.parse_args()
    if args.example:
        case_plot(args.example)
    else:
        for group in TITLES:
            case_plot(group)
        comparisons()
        plot_bias()
