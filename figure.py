"""Plot day-level D06 repeatability and matched full-trajectory gains."""
from verify import rows, D, PRIMARY, RESULTS

cases = rows("cases", D)
d06 = {(r["scenario"], r["day"]): float(r["within"])
       for r in rows("diagnostics", D) if r["feature"] == "D06"}
limit = max(abs(int(r["drop_T2"])) for r in cases)
for zh in (True, False):
    def lang(en, cn):
        return cn if zh else en

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="466" viewBox="0 0 1040 466">',
           '<rect width="1040" height="466" rx="14" fill="#f4f7f8"/>',
           '<g font-family="Segoe UI, Noto Sans CJK SC, sans-serif" fill="#133744">']

    def label(x, y, s, size=15, align="middle", bold=400, color="#133744"):
        svg.append(f'<text x="{x}" y="{y}" font-weight="{bold}" text-anchor="{align}" '
                   f'font-size="{size}" fill="{color}">{s}</text>')

    label(30, 39, lang("Temporal repeatability and the effect of adding T2",
                       "时间结构偏移的日内重复性与加入 T2 的实际收益"), 24, "start", 650)
    label(30, 69, lang("Each dot represents one target day. Positive values mean fewer phoneme errors with T2.",
                       "每点代表一个目标日。纵轴为在 A5+S3+B2 上加入 T2 后减少的音素错误数，负值表示错误增加。"), 16, "start")
    low = min(d06.values())
    lo = int(low * 10) / 10
    high = ((limit + 49) // 50) * 50
    for i, sc in enumerate(PRIMARY):
        x0 = 63 + 331*i
        group = [r for r in cases if r["scenario"] == sc]
        label(x0+134, 111, sc.upper().replace("_", "-") + f"   ·   n = {len(group)}", 17, bold=650)
        for tick in (-high, 0, high):
            y = 257 - 122*tick/high
            stroke = "#708595" if tick == 0 else "#d1dee3"
            svg.append(f'<path d="M{x0} {y}h268" stroke="{stroke}"/>')
            label(x0-8, y+5, tick, 13, "end")
        for tick in (lo,(1+lo)/2,1):
            label(x0+268*(tick-lo)/(1-lo), 402, f"{tick:.2f}", 14)
        for r in group:
            cos = d06[sc, r["day"]]
            gain = int(r["drop_T2"])
            color = "#00766e" if gain > 0 else "#bf5126" if gain < 0 else "#7d8892"
            x, y = x0+268*(cos-lo)/(1-lo), 257-122*gain/high
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" stroke="white" fill="{color}" '
                       f'fill-opacity=".84"><title>{r["day"]} · {cos:.3f} · {gain:+}</title></circle>')
            if sc == "t15_h15" and r["day"] == "t15.D12":
                label(x-10, y+4, "D12  −118", 14, "end", 650, color)
    label(520, 444, lang("D06   ·   Mean within-day cosine similarity →", "D06   ·   同日独立句组的平均余弦相似度 →"), 17)
    svg.append("</g></svg>")
    (RESULTS.parent / ("temporal.zh.svg" if zh else "temporal.svg")).write_text(
        "\n".join(svg), encoding="utf8", newline="\n")
