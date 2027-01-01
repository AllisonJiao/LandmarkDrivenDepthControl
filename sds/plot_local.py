"""Draw the two local error comparisons after score_local.py."""
import csv
from functools import lru_cache
from statistics import mean
from PIL import Image, ImageDraw, ImageFont
from score_local import OUT, SHAPES

INK, MUTED = "#162D44", "#516779"
COLORS = ("#007D74", "#B54923")


@lru_cache(None)
def font(size, bold):
    for family in ("segoeui" + ("b" if bold else ""), "DejaVuSans" + ("-Bold" if bold else "")):
        try:
            return ImageFont.truetype(family + ".ttf", size * 2)
        except OSError:
            pass
    raise OSError("Install Segoe UI or DejaVu Sans to render the plots")


def chart(rows, scope):
    im = Image.new("RGB", (2400, 1880), "#F7F9FB")
    draw = ImageDraw.Draw(im)

    def label(x, y, value, size=16, color=INK, bold=False, anchor="lm"):
        draw.text((2*x, 2*y), value, fill=color, font=font(size, bold), anchor=anchor)

    def line(points, color, width=1):
        draw.line([(2*x, 2*y) for x, y in points], fill=color, width=2*width)

    def dot(x, y, radius, color):
        draw.ellipse((2*(x-radius), 2*(y-radius), 2*(x+radius), 2*(y+radius)), fill=color)

    label(42, 39, "Local shape error at " + ("fixed sites" if scope == "fixed" else "active handles"), 32, INK, True)
    label(43, 85, "P3  /  SDS with soft edges     •     5 shapes, 2 seeds     •     Lower is better", 19, MUTED)
    line([(42, 116), (1158, 116)], "#CBD6DF")
    label(42, 151, "Handles per sheet", 16, MUTED, True)
    for j, metric in enumerate(("relief_rmse_px", "normal_mae_deg")):
        color = COLORS[j]
        xs = [264 + j*485 + i*176 for i in range(3)]
        label(xs[1], 149, ("Relief RMSE  (px)", "Mean normal error  (degrees)")[j],
              21, color, True, "mm")
        for x, k in zip(xs, (4, 8, 16)):
            label(x, 187, str(k), 18, INK, True, "mm")
        for i, shape in enumerate(("all", *SHAPES)):
            y = 251 + i*103
            if j == 0:
                draw.rectangle((64, 2*y-91, 2336, 2*y+101), fill="#E7EFF5" if i == 0 else "white")
                name = "Five-shape mean" if not i else shape.replace("_", " ").capitalize()
                label(45, y, name, 18, INK, True)
            data = [r for r in rows if r["scope"] == scope and r["method"] == "P3"
                    and (shape == "all" or r["shape"] == shape)]
            def series(cond, seed=None):
                return [mean(float(r[metric]) for r in data if r["condition"] == cond
                             and int(r["per_sheet"]) == k and (seed is None or r["seed"] == seed))
                        for k in (4, 8, 16)]
            def points(values):
                return [(x, y+40 - v*(5.4 if not j else 3.3)) for x, v in zip(xs, values)]
            line([(xs[0]-18, y+40), (xs[-1]+18, y+40)], "#DCE4EA")
            line(points(series("default")), "#98A8B6", 2)
            for seed in ("0", "1"):
                for x, yy in points(series("sds", seed)):
                    dot(x + (12 if seed == "1" else -12), yy, 3, ("#66ADA6", "#D89071")[j])
            vals = series("sds")
            pts = points(vals)
            line(pts, color, 3)
            for (x, yy), value in zip(pts, vals):
                dot(x, yy, 5, color)
                label(x, yy-16, f"{value:.2f}", 16, color, True, "mm")
    label(43, 851, "Colored line = seed mean       Small dots = individual seeds       Gray line = default inflation", 17, INK)
    note = ("Same 32 candidate sites per shape at every count." if scope == "fixed"
            else "Sites change with handle count. Only the handles used by each run are scored.")
    label(43, 894, note + "   Sites without valid reference support are omitted.", 16, MUTED)
    im.save(OUT / f"{scope}.png")


if __name__ == "__main__":
    with open(OUT / "scores.csv") as file:
        rows = list(csv.DictReader(file))
    for scope in ("fixed", "active"):
        chart(rows, scope)
