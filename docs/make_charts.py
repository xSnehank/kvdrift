"""Draw the README charts from the numbers in the published reports.

    python docs/make_charts.py

Standard library only. Each chart is written for light and dark pages.
"""

from pathlib import Path

INK = {
    "light": {"text": "#191919", "muted": "#666666", "grid": "#e4e4e4", "mark": "#257de0"},
    "dark": {"text": "#efefef", "muted": "#9c9c9c", "grid": "#333a42", "mark": "#338ced"},
}

# (label, note, drop, low, high) in points of first-token probability
LENGTH = [  # docs/rtx5060-fp8.md
    ("8k tokens", "", 1.3, -0.3, 2.9),
    ("32k tokens", "", 3.2, 1.3, 5.1),
    ("64k tokens", "", 5.4, 3.5, 7.3),
]
CAUSE = [  # docs/rtx5060-fp8-cause.md
    ("Regular 8-bit", "8-bit query, fixed scale", 12.8, 9.3, 16.4),
    ("8-bit cache only", "16-bit query, fixed scale", 7.1, 5.2, 9.1),
    ("Self-scaling 8-bit", "16-bit query, own scales", 3.0, 1.2, 4.8),
]

FORMATS = [  # docs/qwen25-fp8.md: (label, note, percent right)
    ("Uncompressed", "", 99.4),
    ("fp8", "", 0.6),
    ("fp8, own scales", "fp8_per_token_head", 0.1),
    ("fp8, except first layer", "--kv-cache-dtype-skip-layers 0", 98.7),
    ("int8, own scales", "int8_per_token_head", 97.0),
]


def bars(rows, title, subtitle, axis, ink):
    width, left, right, top, row = 760, 230, 60, 76, 44
    bottom = top + row * len(rows)
    scale = (width - left - right) / 100

    def text(px, py, s, size=14, fill="text", weight=400):
        return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" '
                f'font-weight="{weight}" fill="{ink[fill]}">{s}</text>')

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {bottom + 30}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
        f'aria-label="{title}. {subtitle}">',
        text(0, 20, title, 18, weight=600),
        text(0, 44, subtitle, 13, "muted"),
    ]
    for i, (label, note, value) in enumerate(rows):
        y = top + row * i + row / 2 - 4
        out.append(text(0, y + (0 if note else 5), label, 14, weight=500))
        if note:
            out.append(text(0, y + 16, note, 11, "muted"))
        w = max(value * scale, 2)
        r = min(4, w / 2)
        out.append(f'<path d="M{left} {y - 9}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{18 - 2 * r}'
                   f'a{r} {r} 0 0 1 -{r} {r}h-{w - r:.1f}z" fill="{ink["mark"]}"/>')
        out.append(text(left + w + 8, y + 5, f"{value:.1f}%", 14, weight=600))
    out.append(f'<line x1="{left}" x2="{left}" y1="{top}" y2="{bottom - 8}" '
               f'stroke="{ink["muted"]}" stroke-width="1"/>')
    out.append(text(left, bottom + 14, axis, 12, "muted"))
    return "\n".join([*out, "</svg>"]) + "\n"


def chart(rows, title, subtitle, axis, ticks, ink):
    width, left, right, top, row = 760, 190, 40, 84, 52
    lo, hi = min(ticks[0], 0), ticks[-1]
    bottom = top + row * len(rows)

    def x(v):
        return left + (v - lo) / (hi - lo) * (width - left - right)

    def text(px, py, s, size=14, fill="text", anchor="start", weight=400):
        return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" font-weight="{weight}" '
                f'fill="{ink[fill]}" text-anchor="{anchor}">{s}</text>')

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {bottom + 52}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
        f'aria-label="{title}. {subtitle}">',
        text(0, 20, title, 18, weight=600),
        text(0, 44, subtitle, 13, "muted"),
    ]
    for t in ticks:
        zero = t == 0
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{bottom}" '
                   f'stroke="{ink["muted" if zero else "grid"]}" stroke-width="1"/>')
        out.append(text(x(t), bottom + 18, "0" if zero else f"{t:g}", 12, "muted", "middle"))
    out.append(text(left, bottom + 40, axis, 12, "muted"))
    for i, (label, note, drop, low, high) in enumerate(rows):
        y = top + row * i + row / 2 - 4
        out.append(text(0, y + (0 if note else 5), label, 14, weight=500))
        if note:
            out.append(text(0, y + 17, note, 12, "muted"))
        out.append(f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y}" y2="{y}" '
                   f'stroke="{ink["mark"]}" stroke-width="2" stroke-linecap="round"/>')
        out.append(f'<circle cx="{x(drop):.1f}" cy="{y}" r="6" fill="{ink["mark"]}"/>')
        out.append(text(x(drop), y - 12, f"{drop:.1f}", 13, anchor="middle", weight=600))
    return "\n".join([*out, "</svg>"]) + "\n"


def main():
    folder = Path(__file__).parent / "img"
    folder.mkdir(exist_ok=True)
    axis = "Points of probability lost on the first token of the right answer, with 95% intervals"
    for mode, ink in INK.items():
        (folder / f"formats-{mode}.svg").write_text(bars(
            FORMATS, "Some 8-bit caches break a model without any error",
            "Qwen2.5-1.5B in vLLM 0.35.0 on an RTX 5060, prompts of 2k to 32k tokens",
            "Questions answered correctly, out of 900 per format", ink), encoding="utf-8")
        (folder / f"length-{mode}.svg").write_text(chart(
            LENGTH, "The longer the prompt, the more an 8-bit cache costs",
            "Llama-3.2-1B on an RTX 5060 with vLLM 0.35.0, compared with an uncompressed cache",
            axis, [0, 2, 4, 6, 8], ink), encoding="utf-8")
        (folder / f"cause-{mode}.svg").write_text(chart(
            CAUSE, "Two parts of the loss can be avoided",
            "Same model and GPU, 64k-token prompts, vLLM's Triton attention",
            axis, [0, 4, 8, 12, 16], ink), encoding="utf-8")


if __name__ == "__main__":
    main()
