"""Heatmap of paired changes and a dense 3D comparison for the fixed sweep."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from fixed_pressure import DEST, SHAPES, METRICS, LEVELS, ev, LocalMetrics
from score_local import Scene
from plot_local import font
from surface_maps import array, surface, viewer


def chart(rows):
    lookup = {(r["group"],int(r["reduction_pct"])):r for r in rows}
    im = Image.new("RGB",(2880,1960),"#f5f8fa")
    draw = ImageDraw.Draw(im)
    ink = "#16344a"
    def label(x,y,txt,size=16,bold=False,color=ink,anchor="mm"):
        draw.text((2*x,2*y),txt,font=font(size,bold),fill=color,anchor=anchor)
    def rect(x,y,w,h,c):
        draw.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    label(32,44,"How pressure reduction changes shape error",34,True,anchor="lm")
    label(32,94,"P3    /    Change from original SDS, averaged over two seeds    /    Each column is a reduction in pressure energy",20,anchor="lm")
    for i,(txt,c) in enumerate([("Lower error","#008478"),("Higher error","#cd582a")]):
        rect(32+i*190,131,22,22,c)
        label(64+i*190,141,txt,18,True,anchor="lm")
    label(421,141,"The outlined columns mark 40%. Each metric uses its own color scale.",18,anchor="lm")
    label(32,229,"Shape",18,True,anchor="lm")
    label(177,217,"Handles",15,True)
    label(177,238,"per sheet",15)
    for j,title in enumerate(["Depth RMSE (px)","Relief RMSE (px)","Normal error (°)"]):
        start=230+j*397
        label(start+189,194,title,21,True)
        for idx,p in enumerate(range(10,61,10)):
            x=start+idx*63
            label(x+30,231,f"{p}%",17,p==40)
            for i,name in enumerate((*SHAPES,"overall")):
                for t,k in enumerate((4,8,16) if name!="overall" else (None,)):
                    y=257+123*i+37*t
                    key=f"{name}_k{k}" if k else name
                    if j==0 and idx==0:
                        if t==0:
                            label(30,y+(55 if k else 18),name.replace("_"," ").capitalize(),18,True,anchor="lm")
                        label(177,y+17,str(k) if k else "All",17,True)
                    value=float(lookup[key,p]["delta_"+METRICS[j]])
                    end=(0,108,101) if value<0 else (191,68,24)
                    frac=min(1,abs(value)/(2.3,1.9,1.5)[j])**.72
                    fill=tuple(round(252+(c-252)*frac) for c in end)
                    rect(x,y,61,35,fill)
                    text=f"{value:+.2f}" if abs(value)>=.005 else "0.00"
                    label(x+30,y+17,text,15,k is None,"white" if frac>.65 else ink)
            if p==40:
                draw.rectangle((2*x-2,508,2*x+123,1820),outline=ink,width=4)
    label(32,949,"Negative values indicate improvement. Overall means give equal weight to all 30 original runs. Values round to two decimals.",17,anchor="lm")
    im.save(DEST/"heatmap.png")


def surfaces(rows):
    data={}
    by_key={(r["shape"],int(r["per_sheet"]),int(r["seed"]),int(r["reduction_pct"])):r for r in rows}
    for shape in SHAPES:
        root=Path(ev.TARGETS)/shape
        s=Scene(root/"scene.json")
        t=ev.Target(shape)
        gt,valid=ev.gt_heights(s,t,ev.z_offset(t)[0])
        local=LocalMetrics(s,gt,valid,range(s.n))
        _,sites=ev.load_basis(root/"basis/fps_k16/basis_P3.json")
        obj=dict(xy=array(s.V[:,:2]),faces=s.F.ravel().tolist(),runs={})
        options={}
        for k in (4,8,16):
            D,v=ev.load_basis(root/f"basis/fps_k{k}/basis_P3.json")
            for seed in (0,1):
                tag=f"k{k}-{seed}"
                options[tag]=f"{k} per sheet · seed {seed}"
                panels=[]
                for p in LEVELS:
                    r=by_key[shape,k,seed,p]
                    u=s.u0+D@((np.square(json.loads(r["factors"]))-1)*s.u0[v])
                    h=np.sign(u)*np.sqrt(abs(u))
                    details=local.details(h)
                    score=local.summarize([details[i] for i in sites])
                    score["depth_px"]=ev.depth_error(s,h,gt,valid,t.max_thickness)["mean_px"]
                    for m in METRICS:
                        np.testing.assert_allclose(score[m],float(r[m]),atol=1e-6)
                    panels.append(surface(s,h,v,details,score))
                obj["runs"][tag]=panels
        data[shape]=obj
    data["lime"]["layout"]=dict(title="P3 · Pressure energy reduction",options=options,
                                labels=["Original","Selected","60%"],selectLevel=True)
    viewer(data,DEST/"surfaces.html")


if __name__=="__main__":
    with (DEST/"summary.csv").open() as f:
        chart(list(csv.DictReader(f)))
    with (DEST/"fits.csv").open() as f:
        surfaces(list(csv.DictReader(f)))
