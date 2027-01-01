"""Generate linked 3D comparisons and a compact two-seed summary."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from compare_pressure_pairs import REPORT, METHODS, METRICS, ev, LocalMetrics, Scene
from plot_local import font
from surface_maps import array, surface, viewer

LABELS = ["Original", "Post 10%", "Post 25%", "In-loop"]
COLORS = ["#47627a","#008074","#6248af","#c65020"]


def surfaces(rows):
    data = {}
    for name in ("lime","blub"):
        root = Path(ev.TARGETS) / name
        scene = Scene(root/"scene.json")
        target = ev.Target(name)
        gt, valid = ev.gt_heights(scene,target,ev.z_offset(target)[0])
        metrics = LocalMetrics(scene,gt,valid,range(scene.n))
        _,sites = ev.load_basis(root/"basis/fps_k16/basis_P3.json")
        obj = dict(xy=array(scene.V[:,:2]), faces=scene.F.ravel().tolist(), runs={})
        options = {}
        for k in (8,4,16):
            D,v = ev.load_basis(root/f"basis/fps_k{k}/basis_P3.json")
            for seed in (0,1):
                tag = f"k{k}-{seed}"
                options[tag] = f"{k} per sheet · seed {seed}"
                obj["runs"][tag] = []
                for mode in METHODS:
                    r = next(r for r in rows if (r["shape"],r["per_sheet"],r["seed"],r["mode"]) ==
                             (name,str(k),str(seed),mode))
                    f = np.array(json.loads(r["factors"]))
                    u = scene.u0 + D @ ((f*f-1)*scene.u0[v])
                    h = np.sign(u)*np.sqrt(abs(u))
                    detail = metrics.details(h)
                    score = metrics.summarize([detail[i] for i in sites])
                    score["depth_px"] = ev.depth_error(scene,h,gt,valid,target.max_thickness)["mean_px"]
                    for m in METRICS[:3]:
                        np.testing.assert_allclose(score[m],float(r[m]),atol=1e-5)
                    obj["runs"][tag].append(surface(scene,h,v,detail,score))
        obj["layout"] = dict(title="P3 · Pressure regularization",labels=LABELS,options=options)
        data[name]=obj
    viewer(data,REPORT/"surfaces.html")


def chart(rows):
    im=Image.new("RGB",(2400,1580),"#F1F5F7")
    draw=ImageDraw.Draw(im)
    def text(x,y,s,size=16,bold=False,color="#19344C",anchor="mm"):
        draw.text((x*2,y*2),s,font=font(size,bold),fill=color,anchor=anchor)
    text(36,40,"Pressure regularization in P3",30,True,anchor="lm")
    text(36,84,"Mean of seeds 0 and 1    /    Lower errors are better    /    Each chart starts at zero",18,anchor="lm")
    for i,label in enumerate(LABELS):
        x=42+218*i
        draw.line((2*x,254,2*(x+32),254),fill=COLORS[i],width=7)
        text(x+44,127,label,18,True,COLORS[i],"lm")
    for col,(metric,title) in enumerate(zip(METRICS,["Depth RMSE (px)","Relief RMSE (px)","Normal error (°)"])):
        left=134+col*349
        text(left+159,178,title,20,True)
        values=np.array([[[np.mean([float(r[metric]) for r in rows if r["shape"]==shape and
                        r["mode"]==method and r["per_sheet"]==str(k)]) for k in (4,8,16)]
                        for method in METHODS] for shape in ("lime","blub")])
        top=np.ceil(values.max())
        for i,shape in enumerate(("Lime","Blub")):
            y=205+i*255
            draw.rectangle((2*left,2*y,2*(left+335),2*(y+242)),fill="white")
            if not col:
                text(64,y+108,shape,22,True)
            for frac in (0,.5,1):
                yy=y+198-frac*170
                draw.line((2*(left+46),2*yy,2*(left+317),2*yy),fill="#D0DDE5",width=2)
                text(left+34,yy,f"{frac*top:g}",14,color="#506678",anchor="rm")
            for j,k in enumerate((4,8,16)):
                text(left+67+j*116,y+220,str(k),16,True)
            for a,c in enumerate(COLORS):
                points=[(2*(left+67+j*116),2*(y+198-170*v/top)) for j,v in enumerate(values[i,a])]
                draw.line(points,fill=c,width=5)
                for x,yy in points:
                    draw.ellipse((x-9,yy-9,x+9,yy+9),fill=c,outline="white",width=2)
    text(660,729,"Handles per sheet",17,True)
    text(36,765,"Post percentages specify the allowed change in the mass-weighted deformation. In-loop uses a pressure weight of 1.",16,anchor="lm")
    im.save(REPORT/"comparison.png")


if __name__=="__main__":
    with (REPORT/"paired.csv").open() as file:
        rows=list(csv.DictReader(file))
    chart(rows)
    surfaces(rows)
