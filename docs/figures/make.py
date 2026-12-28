"""Regenerate the SVG figures: python docs/figures/make.py. Numbers are copied from the files named in SOURCE."""
from html import escape
from pathlib import Path

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1b1b1a", "#66655f", "#e4e3de"
OUT = Path(__file__).parent


def chart(name, title, subtitle, series, rows, fmt, source, width=760):
    """Horizontal bars. rows = [(label, [value per series])]."""
    left, right, bar, gap = 230, 70, 16 if len(series) == 1 else 13, 2
    group = len(series) * (bar + gap) + 14
    top = 92 if len(series) > 1 else 72
    height = top + group * len(rows) + 34
    peak = max(v for _, values in rows for v in values)
    scale = (width - left - right) / peak
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="system-ui, sans-serif" role="img" aria-label="{escape(title)}">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="20" y="28" font-size="17" font-weight="600" fill="{INK}">{escape(title)}</text>',
           f'<text x="20" y="50" font-size="13" fill="{MUTED}">{escape(subtitle)}</text>']
    if len(series) > 1:
        x = 20
        for label, colour in zip(series, (BLUE, ORANGE)):
            out += [f'<rect x="{x}" y="64" width="11" height="11" rx="2" fill="{colour}"/>',
                    f'<text x="{x + 17}" y="74" font-size="12" fill="{INK}">{escape(label)}</text>']
            x += 40 + 7 * len(label)
    out.append(f'<line x1="{left}" y1="{top - 6}" x2="{left}" y2="{height - 30}" stroke="{GRID}"/>')
    y = top
    for label, values in rows:
        mid = y + (group - 14) / 2
        out.append(f'<text x="{left - 10}" y="{mid + 4}" font-size="13" text-anchor="end" fill="{INK}">{escape(label)}</text>')
        for series_name, value, colour in zip(series, values, (BLUE, ORANGE)):
            w = max(value * scale, 1.5) if value > 0 else 0     # nothing or a loss: the number alone
            text = fmt.format(value)
            if w:
                out.append(f'<path d="M{left} {y}h{max(w - 4, 0):.1f}q4 0 4 4v{bar - 8}q0 4 -4 4H{left}z" fill="{colour}">'
                           f'<title>{escape(label)} · {escape(series_name)}: {text}</title></path>')
            out.append(f'<text x="{left + w + 6:.1f}" y="{y + bar - 3}" font-size="12" fill="{MUTED}">{text}</text>')
            y += bar + gap
        y += 14
    out.append(f'<text x="20" y="{height - 10}" font-size="11" fill="{MUTED}">Source: {escape(source)}</text></svg>')
    (OUT / f"{name}.svg").write_text("\n".join(out) + "\n")


chart("index-cost", "As a vector index, the tree needs more comparisons than HNSW",
      "Share of the corpus compared per query to reach 95% agreement with exact search. Lower is better.",
      ["SciFact", "FiQA 12k"],
      [("HNSW", [6.5, 3.5]), ("IVF, rebuilt", [21.5, 10.9]), ("Tree, 1 centroid", [24.5, 13.0]),
       ("Tree, 3 centroids", [28.9, 16.2]), ("Tree as in the paper", [33.2, 21.1])],
      "{:.1f}%", "research/REPORT.md, section 4.1")
chart("clustering", "Topic map: quality against stability",
      "Two-year stream, 19,561 papers. Higher is better on both. Neighbours is relative to batch k-means.",
      ["Neighbours kept together", "Papers that keep their topic"],
      [("Topic budget (chosen)", [101, 79]), ("Online k-means", [97, 93]), ("Coherence splitting", [97, 55]),
       ("Size limit 64 (paper-like)", [92, 50]), ("Batch k-means", [100, 52])],
      "{:.0f}%", "research/ARCHITECTURE.md, section 3.1. BIRCH omitted: half its topics hold one paper.")
chart("trends", "A growth percentage mostly reports noise; a significance test does not",
      "Topics flagged per check. Shuffled dates contain no trends, so every flag there is false.",
      ["Real dates", "Shuffled dates"],
      [("\"Grew 25%\" rule", [26.4, 14.3]), ("Binomial test + FDR", [12.6, 0.1])],
      "{:.1f}", "research/ARCHITECTURE.md, section 3.4")
chart("feed", "Blending similarity with a classifier ranks saved interests best",
      "AUC with 1,117 authors as stand-in readers. 0.5 is guessing.",
      ["AUC"],
      [("Similarity + classifier", [0.768]), ("Similarity to saved", [0.758]), ("arXiv category only", [0.640]), ("Same topic only", [0.570]),
       ("Newest first", [0.474])],
      "{:.3f}", "research/ARCHITECTURE.md 3.7; research/iteration-4")
chart("answers", "Everything else equal, the paper's tree answers no better than exact search",
      "Accuracy in points above flat vector search. 1,000 questions per set.",
      ["In the paper (Table 1)", "Here: same reader, same number of passages"],
      [("QuALITY", [21.6, 0.2]), ("MuSiQue", [11.5, 0.0]), ("PopQA", [10.4, 0.0]), ("HotpotQA", [10.3, -0.5])],
      "{:.1f}", "arXiv 2612.25238, Table 1; bench/results/. MuSiQue, PopQA: same passages, so same answers.")
