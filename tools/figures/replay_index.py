"""Write docs/replays/index.html and README.md: a generation x seed table of live showcase replays."""
import re, json, glob, os
D = "docs/replays"; BASE = "https://raw.githack.com/Draita/learned-cost-planning/main/docs/replays/"
def outcome(f):
    h = open(f, encoding="utf-8").read(); i = re.search(r"const D\s*=\s*", h).end(); d = json.JSONDecoder().raw_decode(h, i)[0]
    return d["outcome"], d["frames"][-1][0] - d["frames"][0][0]
gens = sorted({os.path.basename(f).split("-seed")[0] for f in glob.glob(f"{D}/*-seed*.html")}, key=lambda g: (g == "final", g))
seeds = sorted({re.search(r"seed(\d+)", f).group(1) for f in glob.glob(f"{D}/*-seed*.html")})
cell = {(g, s): outcome(f"{D}/{g}-seed{s}.html") for g in gens for s in seeds if os.path.exists(f"{D}/{g}-seed{s}.html")}
md = ["# Live showcase replays (`lcp15`)", "", "Each generation's hunter and player play the same three showcase seeds. Click a cell to open the interactive replay.", "",
      "| generation | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
md += [f"| {g} | " + " | ".join(f"[{cell[g, s][0]} @ {cell[g, s][1]}]({BASE}{g}-seed{s}.html)" if (g, s) in cell else "" for s in seeds) + " |" for g in gens]
open(f"{D}/README.md", "w").write("\n".join(md) + "\n")
C = {"dead": "#c0392b", "escaped": "#2a9d6f", "timeout": "#9aa0a6"}
rows = "".join(f"<tr><th>{g}</th>" + "".join(f'<td><a style="color:{C.get(cell[g, s][0], "#000")}" href="{g}-seed{s}.html">{cell[g, s][0]} @ {cell[g, s][1]}</a></td>' if (g, s) in cell else "<td></td>" for s in seeds) + "</tr>" for g in gens)
open(f"{D}/index.html", "w").write(f"""<!DOCTYPE html><meta charset=utf-8><title>lcp15 live replays</title>
<style>body{{font:15px system-ui;margin:2em}}td,th{{padding:.3em .9em;border-bottom:1px solid #ddd}}a{{text-decoration:none;font-weight:600}}</style>
<h1>lcp15 live showcase replays</h1><p>Rows are generations; columns are seeds. Outcome @ ticks; red = player dead (hunter win), green = escaped, grey = timeout.</p>
<table><tr><th>generation</th>{''.join(f'<th>seed {s}</th>' for s in seeds)}</tr>{rows}</table>""")
print("\n".join(md))
