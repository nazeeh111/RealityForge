"""A self-contained SVG built from the 25 video motion score rows."""

from __future__ import annotations

from html import escape

from forge.sources import ROOT
from scripts.check_board import indexed, table


def draw():
    data = indexed(table(ROOT / "results/video/motion.csv"), "record", "method")
    names = sorted({k for k, _ in data})
    inks = ["#293a49", "#a8481f", "#006859"]

    def val(k, method):
        return float(data[k, method]["mm"])

    x = lambda v: 146 + 6.04 * v
    marks = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 828" width="980" height="828" role="img" aria-labelledby="title desc">',
        '<title id="title">Prediction error on all 25 recorded takes</title>',
        '<desc id="desc">With the same video inputs, archive correction improves all 25 rod forecasts. The tracked-start comparison has less error in 24 of 25 cases.</desc>',
        '<rect width="980" height="828" fill="#fcfcf9" />',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1a3342">',
    ]

    def label(x, y, value, sz=15, weight=400, align="start", color="#263c49"):
        marks.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{align}" font-size="{sz}" font-weight="{weight}" fill="{color}">{escape(str(value))}</text>'
        )

    def marker(x, y, index):
        ink = inks[index]
        if index == 0:
            marks.append(
                f'<path d="M{x:.1f} {y - 7}v14" stroke="{ink}" stroke-width="2.5" />'
            )
        elif index == 1:
            marks.append(
                f'<rect x="{x - 4.5:.1f}" y="{y - 4.5}" width="9" height="9" stroke="{ink}" stroke-width="2" fill="#fff"/>'
            )
        else:
            marks.append(f'<circle cx="{x:.1f}" cy="{y}" r="5.5" fill="{ink}"/>')

    label(26, 40, "How much does the first observation matter?", 27, 700)
    label(
        26,
        68,
        "Mean error over 56 interior points per take, in millimetres. Lower is better.",
        17,
    )
    for i, (x0, name) in enumerate(
        [
            (30, "Two tracked poses + tracked grips"),
            (353, "Video, rod alone"),
            (587, "Video, rod + archive correction"),
        ]
    ):
        marker(x0, 100, i)
        label(x0 + 14, 105, name, 16, 600, color=inks[i])
    label(26, 139, "Take", 15, 600)
    for n in range(0, 101, 20):
        xx = x(n)
        marks.append(f'<path d="M{xx:.1f} 150V771" stroke="#dbe1de" />')
        label(xx, 139, n, 14, 400, "middle")
    label(854, 139, "Tracked", 14, 600, "end", inks[0])
    label(938, 139, "Video +", 14, 600, "end", inks[2])
    for i, name in enumerate(names):
        y = 163 + 24 * i + (10 if i >= 16 else 0) + (10 if i >= 19 else 0)
        if i in (0, 16, 19):
            marks.append(f'<path d="M24 {y - 13}H951" stroke="#b0bebb"/>')
        label(26, y + 5, name[4:6] + "/" + name[6:8] + "  " + name[9:], 14)
        vals = [val(name, m) for m in ("known_initial", "rod", "joint")]
        xx = [x(v) for v in vals]
        marks.append(
            f'<path d="M{xx[1]:.1f} {y}H{xx[2]:.1f}" stroke="#96aca8" stroke-width="3"/>'
        )
        for j in [1, 2, 0]:
            marker(xx[j], y, j)
        label(854, y + 5, f"{vals[0]:.1f}", 15, 400, "end", inks[0])
        label(938, y + 5, f"{vals[2]:.1f}", 15, 600, "end", inks[2])
    label(
        26,
        806,
        "All takes use one apparatus. The video-only predictor uses eight earlier calibration recordings.",
        15,
    )
    marks.append("</g></svg>")
    return "\n".join(marks) + "\n"


if __name__ == "__main__":
    print(draw(), end="")
