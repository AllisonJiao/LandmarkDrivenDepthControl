"""Visualize paired errors after matching each seed's final pressure energy."""
import csv
from PIL import Image, ImageDraw
from plot_local import font
from pressure_sweep import OUT, METRICS
import numpy as np


def plot(rows):
    ink, muted, blue, orange = "#16364c", "#506778", "#016e79", "#bf491d"
    im = Image.new("RGB",(2400,1500),"#f2f5f8")
    d = ImageDraw.Draw(im)
    def label(x,y,s,pt=16,bold=False,c=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(pt,bold),fill=c,anchor=anchor)
    def line(x,y,x2,y2,c,w=1):
        d.line((2*x,2*y,2*x2,2*y2),fill=c,width=2*w)
    def dot(x,y,c,r=5):
        d.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c)
    label(32,38,"P3   /   Comparing fits at equal pressure energy",29,True)
    label(32,85,"8 handles per sheet    •    Error against the reference    •    Farther left is better within each panel",18,c=muted)
    for x,c,title in [(40,blue,"In-loop"),(211,orange,"Matched post-processing")]:
        dot(x,129,c,6)
        label(x+17,129,title,17,True,c)
    line(538,118,538,140,muted,2)
    label(554,129,"Original SDS",17,True,muted)
    label(784,129,"Labels show the two method means",16,c=muted)
    label(34,181,"Weight",16,True)
    label(105,181,"Reduction",16,True)
    for j,title in enumerate(("Depth RMSE (px)","Relief RMSE (px)","Normal error (°)")):
        label(376+323*j,181,title,18,True,anchor="mm")
    for i,shape in enumerate(("lime","blub")):
        y0=210+239*i
        d.rectangle((44,2*y0,2356,2*(y0+229)),fill="white")
        label(34,y0+22,shape.capitalize(),18,True)
        points=[]
        for w in (5,10,20):
            a=[r for r in rows if r["shape"]==shape and int(r["weight"])==w]
            if not a:
                points.append(None)
                continue
            means=np.array([[float(next(r[m] for r in a if r["mode"]==mode))
                             for m in METRICS[:3]] for mode in ("original","in_loop","post")])
            loop=next(r for r in a if r["mode"]=="in_loop")
            points.append(means)
            y=y0+64+58*len([1 for v in (5,10,20) if v<w])
            label(46,y,str(w),18,True)
            label(118,y,f"{float(loop['reduction_pct']):.1f}%",17,c=muted)
            if int(loop["n"])<2:
                label(179,y,"*",18,True,orange)
        if not any(p is not None for p in points):
            continue
        for j in range(3):
            vals=np.concatenate([p[:,j] for p in points if p is not None])
            lo,hi=vals.min(),vals.max()
            left=269+323*j
            for k,p in enumerate(points):
                if p is None:
                    continue
                y=y0+64+58*k
                line(left-15,y,left+229,y,"#e5ecef")
                x0,x1,x2=left+214*(p[:,j]-lo)/max(1e-9,hi-lo)
                line(x0,y-11,x0,y+11,muted,2)
                line(x1,y,x2,y,"#91a8ae",2)
                for xx,idx,c,dy in ((x1,1,blue,-16),(x2,2,orange,16)):
                    dot(xx,y,c)
                    label(xx,y+dy,f"{p[idx,j]:.2f}",14,True,c,"mm")
    label(32,710,"Reduction is the mean percentage decrease from original pressure energy. Each panel has its own scale.  * One matched seed.",15,c=muted)
    im.save(OUT/"comparison.png")


if __name__=="__main__":
    with (OUT/"summary.csv").open() as f:
        plot(list(csv.DictReader(f)))
