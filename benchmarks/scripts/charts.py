# Copyright (c) 2026 Ameeq Hanzlah Sohail
# SPDX-License-Identifier: MIT
"""
Draws the charts of a report, in a light and a dark version, and fills its tables. Needs nothing but Python.

Usage, from the root of the repository: python3 benchmarks/scripts/charts.py FOLDER [README.md ...]
For a new race, FOLDER has runs.csv, which race.sh writes, and can have memory.csv, which measure_memory prints. The
charts go to the folder "charts" in it, and all charts and tables to the file report.md, after the text of machine.txt.
For the published reports, FOLDER is "benchmarks". Its data is in data/avx2 and data/avx512, and the charts go to
charts/avx2 and charts/avx512, and the one that compares both to charts. The Markdown files in it, and all others that are named, get the tables between the lines
<!-- table NAME --> and <!-- end -->. The names of the tables for AVX-512 begin with "avx512 ".
Charts and tables without any runs are left out. The names of the charts for 1 billion values begin with "billion-", and
their runs can also be in a file billion-runs.csv.
"""
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict
from statistics import mean

DATA = {"full-range": "Random", "bell-curve": "Bell curve", "skewed": "Skewed", "clusters": "Clusters",
        "nearly-sorted": "Nearly sorted", "sorted-blocks": "Sorted blocks"}
MORE = {"swapped-neighbours": "Swapped neighbours", "late-values": "Late values", "database-keys": "Database keys",
        "map-positions": "Map positions", "whole-numbers": "Whole numbers"}   # each one for some of the types, in its own tables
TYPES = {"values": "int", "int64": "int64_t", "double": "double", "rows": "32-bit keys + rows", "rows64": "64-bit keys + rows"}
BYTES = {"values": 4, "int64": 8, "double": 8, "rows": 8, "rows64": 16}    # of each value or pair
GREY = ". Grey: it was not faster."
PANELS = ["values", "int64", "double", "rows64"]        # "rows" are sorted by the function for int64_t
ONE = ["thundersort", "vqsort", "x86-simd"]
SEVERAL = ["threads", "x86-simd", "thundersort"]
MILLION, BILLION = 10 ** 6, 10 ** 9
THEMES = {
    "light": {"surface": "#ffffff", "border": "#d1d9e0", "ink": "#191919", "soft": "#59636e", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "ours": "#257de0", "vqsort": "#f47230", "x86-simd": "#00b894", "one": "#eda100", "avx2": "#84b9f3",
              "ramp": ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac"]},
    "dark": {"surface": "#0d1117", "border": "#3d444d", "ink": "#f0f6fc", "soft": "#9198a1", "grid": "#262c36", "axis": "#4b535d",
             "ours": "#338ced", "vqsort": "#e76624", "x86-simd": "#00a888", "one": "#c98500", "avx2": "#1757ac",
             "ramp": ["#0f2f5c", "#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3"]},
}
WIDTH, LEFT, RIGHT = 860, 32, 32


# ---------------------------------------------------------------------------------------- numbers

def number(n):
    """1000000 as 1 million"""
    for size, name in ((BILLION, " billion"), (MILLION, " million")):
        if n >= size and n % (size // 10) == 0:
            return f"{n / size:g}{name}"
    return f"{n:,}"


def short(n):
    for size, name in ((BILLION, "B"), (MILLION, "M"), (1000, "K")):
        if n >= size:
            return f"{n / size:g}{name}" if n % (size // 10) == 0 else f"{n:,}"
    return str(n)


def memory(n, kind):
    """What so many values take"""
    size = n * BYTES[kind]
    return f"{size / BILLION:g} GB" if size >= BILLION else f"{size / MILLION:g} MB"


def seconds(value):
    """Three digits that count, so that short and long times can stand in one table"""
    return f"{value:.{min(4, max(2, 2 - math.floor(math.log10(value))))}f}"


def ticks(largest, count=5):
    """About so many round steps from 0 to at least the largest value"""
    rough = largest / count
    power = 10 ** math.floor(math.log10(rough))
    step = next(s * power for s in (1, 2, 2.5, 5, 10) if s * power >= rough * 0.999)
    return [i * step for i in range(math.ceil(largest / step - 1e-9) + 1)]


def readable(fill):
    """Dark or white text, whichever has more contrast on this color"""
    parts = [int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    light = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "#ffffff" if 1.05 / (light + 0.05) > (light + 0.05) / 0.0597 else "#191919"


# ---------------------------------------------------------------------------------------- drawing

class Chart:
    """An SVG drawing with a title, collected as text"""

    def __init__(self, theme, height, title, subtitle, description, style=""):
        self.colors = c = THEMES[theme]
        self.theme = theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" aria-labelledby="t d">',
            f'<title id="t">{title}</title><desc id="d">{description}</desc>',
            '<style>text{font-family:system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}' + style + "</style>",
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="12" fill="{c["surface"]}" stroke="{c["border"]}"/>',
        ]
        self.text(LEFT, 44, title, 21, weight=650)
        self.text(LEFT, 68, subtitle, 14, "soft")

    def text(self, x, y, text, size=13, color="ink", anchor="start", weight=400, extra=""):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                          f'fill="{self.colors.get(color, color)}"{extra}>{text}</text>')

    def line(self, x1, y1, x2, y2, color="grid", width=1.0, extra=""):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.colors[color]}" stroke-width="{width}"{extra}/>')

    def bar(self, x, y, width, height, color, extra=""):
        """Square at the baseline and rounded at the end"""
        r = min(4, width / 2)
        self.parts.append(f'<path d="M{x:.1f} {y:.1f}h{width - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{height - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{width - r:.1f}z" '
                          f'fill="{self.colors[color]}"{extra}/>')

    def dot(self, x, y, color, radius=4.0):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{self.colors[color]}" stroke="{self.colors["surface"]}" stroke-width="1.5"/>')

    def legend(self, y, sorts, look):
        x = LEFT
        for sort in sorts:
            name, color = look[sort]
            first = color == "ours"
            self.parts.append(f'<rect x="{x:.1f}" y="{y - 10}" width="12" height="12" rx="3" fill="{self.colors[color]}"/>')
            self.text(x + 19, y, name, 14, weight=600 if first else 400)
            x += 19 + len(name) * (7.7 if first else 7.0) + 24

    def save(self, folder, name):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"{name}-{self.theme}.svg"), "w", encoding="utf-8") as file:
            file.write("\n".join(self.parts) + "\n</svg>\n")


def real_time(times):
    """The bars grow in real time once, and then stay. Without animation they are complete from the start."""
    return ("@keyframes run{from{transform:translateX(var(--from))}to{transform:none}}@keyframes show{from{opacity:0}to{opacity:1}}"
            + "".join(f".b{i}{{animation:run {t:.2f}s linear both}}.v{i}{{animation:show .25s linear {t:.2f}s both}}" for i, t in enumerate(times))
            + "@media (prefers-reduced-motion:reduce){" + ",".join(f".{c}{i}" for c in "bv" for i in range(len(times))) + "{animation:none}}")


def draw_race(folder, name, title, subtitle, times, look, facts):
    """One group of bars, and a large number next to it"""
    sorts = list(times)
    style = real_time(times.values())
    for theme in THEMES:
        chart = Chart(theme, 290, title, subtitle, "Bar chart. " + ", ".join(f"{look[s][0]} {times[s]:.2f} seconds" for s in sorts) + ".", style)
        chart.text(LEFT, 176, facts[0], 68, weight=700, extra=' letter-spacing="-2"')
        for i, fact in enumerate(facts[1:]):
            chart.text(LEFT + 2, 204 + 19 * i, fact, 14, "soft")
        x = 430
        scale = (WIDTH - RIGHT - x - 72) / max(times.values())
        chart.parts.append(f'<clipPath id="lane"><rect x="{x}" y="90" width="{WIDTH - RIGHT - x}" height="180"/></clipPath>')
        for i, sort in enumerate(sorts):
            y, width, first = 112 + i * 50, times[sort] * scale, i == 0
            chart.text(x - 14, y + 17, look[sort][0], 15, "ink" if first else "soft", "end", 650 if first else 400)
            chart.parts.append('<g clip-path="url(#lane)">')
            chart.bar(x, y, width, 24, look[sort][1], f' class="b{i}" style="--from:-{width:.0f}px"')
            chart.parts.append("</g>")
            chart.text(x + width + 10, y + 17, f"{times[sort]:.2f} s", 15, weight=650 if first else 400, extra=f' class="v{i}"')
        chart.line(x, 98, x, 250, "axis")
        chart.save(folder, name)


def draw_races(folder, name, title, subtitle, groups, look, note):
    """Several groups of bars on one scale, for each (headline, data, lead, averages)"""
    x, thick, step, space = 392, 22, 28, 34
    scale = (WIDTH - RIGHT - x - 68) / max(max(times.values()) for *_, times in groups)
    height = 100 + sum(len(times) * step + space for *_, times in groups) + 26
    for theme in THEMES:
        chart = Chart(theme, height, title, subtitle, "Bar chart. " + " ".join(f"{headline}, {data}: " + ", ".join(f"{look[s][0]} {t:.2f} seconds" for s, t in times.items()) + "." for headline, data, _, times in groups),
                      real_time([t for *_, times in groups for t in times.values()]))
        chart.parts.append(f'<clipPath id="lane"><rect x="{x}" y="90" width="{WIDTH - RIGHT - x}" height="{height - 90}"/></clipPath>')
        y, i = 104, 0
        for k, (headline, data, lead, times) in enumerate(groups):
            if k:
                chart.line(LEFT, y - space / 2 - 3, WIDTH - RIGHT, y - space / 2 - 3)
            top = y + (len(times) * step - 6 - 56) / 2
            chart.text(LEFT, top + 15, headline, 18, weight=650)
            chart.text(LEFT, top + 35, data, 14, "soft")
            chart.text(LEFT, top + 54, lead, 14, weight=600)
            chart.line(x, y - 5, x, y + len(times) * step - 1, "axis")
            for sort, seconds_ in times.items():
                label, color = look[sort]
                first, width = color == "ours", seconds_ * scale
                chart.text(x - 12, y + 16, label, 14, "ink" if first else "soft", "end", 650 if first else 400)
                chart.parts.append('<g clip-path="url(#lane)">')
                chart.bar(x, y, width, thick, color, f' class="b{i}" style="--from:-{width:.0f}px"')
                chart.parts.append("</g>")
                chart.text(x + width + 9, y + 16, f"{seconds_:.2f} s", 15 if first else 14, "ink" if first else "soft", weight=700 if first else 400, extra=f' class="v{i}"')
                y, i = y + step, i + 1
            y += space
        chart.text(LEFT, height - 18, note, 12, "soft")
        chart.save(folder, name)


def draw_bars(folder, name, title, subtitle, groups, look, unit, show, remark=""):
    """One group of bars for each (name, note, averages), and a remark below them"""
    sorts = list(groups[0][2])
    thick, gap, space, top, x = 16, 2, 24, 128, 210
    step = len(sorts) * thick + (len(sorts) - 1) * gap + space
    bottom = top + len(groups) * step - space + 10
    marks = ticks(max(max(times.values()) for _, _, times in groups))
    scale = (WIDTH - RIGHT - x - 56) / marks[-1]
    for theme in THEMES:
        chart = Chart(theme, bottom + (70 if remark else 46), title, subtitle, "Bar chart. " + " ".join(f"{group}: " + ", ".join(f"{look[s][0]} {show(times[s])}" for s in sorts) + "." for group, _, times in groups))
        chart.legend(100, sorts, look)
        for mark in marks:
            chart.line(x + mark * scale, top - 10, x + mark * scale, bottom, "axis" if mark == 0 else "grid")
            chart.text(x + mark * scale, bottom + 20, f"{mark:g} {unit}" if mark else "0", 12, "soft", "middle")
        for i, (group, note, times) in enumerate(groups):
            y = top + i * step
            middle = y + (step - space) / 2 + 5
            chart.text(x - 16, middle - (8 if note else 0), group, 15, anchor="end", weight=600)
            if note:
                chart.text(x - 16, middle + 11, note, 12, "soft", "end")
            for j, sort in enumerate(sorts):
                place, width = y + j * (thick + gap), times[sort] * scale
                chart.bar(x, place, width, thick, look[sort][1])
                chart.text(x + width + 8, place + 12.5, show(times[sort]), 13, "ink" if j == 0 else "soft", weight=650 if j == 0 else 400)
        if remark:
            chart.text(LEFT, bottom + 52, remark, 12, "soft")
        chart.save(folder, name)


def draw_leads(folder, name, title, subtitle, blocks):
    """A table with colors for each (name, {row: {column: lead}}). Darker means a larger lead, up to 4 times."""
    row, x = 32, 210
    height = sum(len(rows) * row + 48 for _, rows in blocks)
    width = (WIDTH - RIGHT - x) / len(DATA)
    for theme in THEMES:
        chart = Chart(theme, 112 + height, title, subtitle,
                      "Table. " + " ".join(f"{block}, {TYPES[t]}: " + ", ".join(f"{DATA[d]} {lead:.1f} times" for d, lead in leads.items()) + "." for block, rows in blocks for t, leads in rows.items()))
        for i, label in enumerate(DATA.values()):
            chart.text(x + (i + 0.5) * width, 104, label, 13, "soft", "middle")
        y = 116
        for block, rows in blocks:
            chart.text(LEFT, y + 18, block, 15, weight=650)
            chart.line(LEFT + 110, y + 13, WIDTH - RIGHT, y + 13)
            y += 30
            for kind, leads in rows.items():
                chart.text(x - 16, y + 20, TYPES[kind], 14, anchor="end")
                for i, data in enumerate(DATA):
                    lead = leads[data]
                    ramp = chart.colors["ramp"]
                    fill = chart.colors["grid"] if lead < 1 else ramp[min(len(ramp) - 1, int((min(lead, 4) - 1) / 3 * len(ramp)))]
                    chart.parts.append(f'<rect x="{x + i * width + 1:.1f}" y="{y + 1}" width="{width - 2:.1f}" height="{row - 2}" rx="4" fill="{fill}"/>')
                    chart.text(x + (i + 0.5) * width, y + 21, f"{lead:.1f}×", 14, readable(fill), "middle", 600)
                y += row
            y += 18
        chart.save(folder, name)


def draw_panels(folder, name, title, subtitle, panels, look, unit, limit=None):
    """Two line charts in a row, or a wide one, one for each (name, sizes, {sort: values})"""
    sorts, gap, high = list(panels[0][2]), 44, 168
    width = (WIDTH - LEFT - RIGHT - gap) / 2 if len(panels) > 1 else WIDTH - LEFT - RIGHT
    lines = math.ceil(len(panels) / 2)
    for theme in THEMES:
        chart = Chart(theme, 118 + lines * (high + 82), title, subtitle,
                      "Line charts. " + " ".join(f"{panel}: " + ", ".join(f"{look[s][0]} " + " ".join(f"{v:.1f}" for v in values[s]) for s in sorts) + f" {unit} for " + " ".join(map(short, sizes)) + "." for panel, sizes, values in panels))
        chart.legend(100, sorts, look)
        for i, (panel, sizes, values) in enumerate(panels):
            left, y = LEFT + i % 2 * (width + gap), 122 + i // 2 * (high + 82)
            x, right, top, bottom = left + 30, left + width - 8, y + 34, y + 34 + high
            marks = ticks(max(limit or 0, max(max(v) for v in values.values())), 4)
            scale = high / marks[-1]
            chart.text(left, y + 14, panel, 15, weight=600)
            for mark in marks:
                chart.line(x, bottom - mark * scale, right, bottom - mark * scale, "axis" if mark == 0 else "grid")
                chart.text(x - 8, bottom - mark * scale + 4, f"{mark:g}", 11, "soft", "end")
            places = [x + 10 + j * (right - x - 20) / max(1, len(sizes) - 1) for j in range(len(sizes))]
            last = -100
            for place, size in zip(places, sizes):
                half = len(short(size)) * 3.1
                if place - half > last + 6:
                    chart.text(place, bottom + 18, short(size), 11, "soft", "middle")
                    last = place + half
            if limit:
                chart.line(x, bottom - limit * scale, right, bottom - limit * scale, "soft", 1.5, ' stroke-dasharray="6 4"')
                chart.text((x + right) / 2, bottom - limit * scale - 6, f"{limit:g} {unit}", 11, "soft", "middle")
            for sort in reversed(sorts):
                points = [(p, bottom - v * scale) for p, v in zip(places, values[sort])]
                chart.parts.append('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in points) + f'" fill="none" stroke="{chart.colors[look[sort][1]]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
                for a, b in points:
                    chart.dot(a, b, look[sort][1])
        chart.save(folder, name)


def draw_runs(folder, name, title, subtitle, runs, look, unit="s"):
    """One panel for each kind of data, one row for each sort, one dot for each run"""
    columns, gap, high, row, top = 3, 28, 204, 42, 128
    sorts = list(next(iter(runs.values())))
    width = (WIDTH - LEFT - RIGHT - (columns - 1) * gap) / columns
    slowest = max(max(v) for m in runs.values() for v in m.values())
    marks = [mark for mark in ticks(slowest, 4) if mark <= slowest]
    scale = (width - 52) / slowest  # Leaves room for the average behind the slowest run
    for theme in THEMES:
        chart = Chart(theme, top + math.ceil(len(runs) / columns) * high - 8, title, subtitle,
                      "Dot plots. " + " ".join(f"{DATA[d]}: " + ", ".join(f"{look[s][0]} {min(v):.2f} to {max(v):.2f}" for s, v in m.items()) + "." for d, m in runs.items()))
        chart.legend(100, sorts, look)
        for i, (data, times) in enumerate(runs.items()):
            x, y = LEFT + i % columns * (width + gap), top + i // columns * high
            chart.text(x, y + 10, DATA[data], 15, weight=600)
            for mark in marks:
                chart.line(x + mark * scale, y + 22, x + mark * scale, y + 22 + 3 * row, "axis" if mark == 0 else "grid")
                chart.text(x + mark * scale, y + 37 + 3 * row, f"{mark:g} {unit}" if mark else "0", 11, "soft", "start" if mark == 0 else "middle")
            for j, (sort, values) in enumerate(times.items()):
                middle = y + 22 + row * (j + 0.5)
                for k, value in enumerate(values):
                    chart.dot(x + value * scale, middle + (k - (len(values) - 1) / 2) * 28 / max(1, len(values) - 1), look[sort][1])
                chart.text(x + max(values) * scale + 12, middle + 4, seconds(mean(values)), 12, "ink" if j == 0 else "soft", weight=650 if j == 0 else 400)
        chart.save(folder, name)


# ---------------------------------------------------------------------------------------- reports

def bold(texts, values):
    """The lowest one in bold, and those that look the same"""
    lowest = texts[values.index(min(values))]
    return [f"**{t}**" if t == lowest else t for t in texts]


def table(head, rows, words=1):
    """Lines of Markdown. All columns after the first words are numbers."""
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" if i < words else "---:" for i in range(len(head))) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def once(rows):
    """Leaves out the first cell of a row if it is the same as above."""
    last, result = None, []
    for row in rows:
        result.append(["" if row[0] == last else row[0]] + row[1:])
        last = row[0]
    return result


class Report:
    def __init__(self, data, charts, name=""):
        self.name = name
        self.charts = charts
        self.tables = {}
        self.runs = defaultdict(lambda: defaultdict(list))
        self.more = defaultdict(lambda: defaultdict(list))
        for path in (os.path.join(data, "runs.csv"), os.path.join(data, "billion-runs.csv")):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as file:
                    for row in csv.DictReader(file):
                        runs = self.more if row["data"] in MORE else self.runs
                        runs[int(row["threads"]), row["type"], int(row["values"]), row["data"]][row["sort"]].append(float(row["seconds"]))
        self.memory = defaultdict(lambda: defaultdict(dict))
        path = os.path.join(data, "memory.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    self.memory[row["type"], int(row["values"])][row["sort"]][row["data"]] = float(row["KB"])
        for key, times in [*self.runs.items(), *self.more.items()]:
            counts = {len(v) for v in times.values()}
            if len(counts) != 1:
                sys.exit(f"Some runs are missing in {data}: {key}")
        self.threads = max(key[0] for key in self.runs)
        self.one = {"thundersort": ("ThunderSort", "ours"), "vqsort": ("Google vqsort", "vqsort"), "x86-simd": ("Intel x86-simd-sort", "x86-simd")}
        self.several = {"threads": (f"ThunderSort, {self.threads} threads", "ours"), "x86-simd": (f"Intel x86-simd-sort, {self.threads} threads", "x86-simd"),
                        "thundersort": ("ThunderSort, 1 thread", "one")}

    def has(self, *key):
        return key in self.runs

    def average(self, *key):
        times = self.runs[key]
        return {s: mean(times[s]) for s in (ONE if key[0] == 1 else SEVERAL) if s in times}

    def passes(self, *key):
        return len(next(iter(self.runs[key].values())))

    def lead(self, *key):
        """How many times as fast ThunderSort is as the better one of the others"""
        ours, *others = self.average(*key).values()
        return min(others if key[0] == 1 else others[:1]) / ours

    def sizes(self, threads, kind, data="full-range", runs=None):
        return sorted(k[2] for k in runs or self.runs if k[0] == threads and k[1] == kind and k[3] == data)

    def largest(self, threads, kind):
        """The most random values of this type"""
        return max(self.sizes(threads, kind))

    def cells(self, key, show=seconds):
        """The averages, with the fastest one in bold"""
        times = list(self.average(*key).values())
        return bold([show(t) for t in times], times)

    def big_groups(self, threads):
        return [(TYPES[t], "", self.average(threads, t, BILLION, "full-range")) for t in TYPES if self.has(threads, t, BILLION, "full-range")]

    # One thread, up to 100 million values

    def draw_one_thread(self):
        sizes = [n for n in (MILLION, 10 * MILLION, 100 * MILLION) if self.has(1, "values", n, "sorted-blocks")]
        if all(self.has(1, t, BILLION, "sorted-blocks") for t in TYPES):
            sizes.append(BILLION)
        kinds = [t for t in TYPES if all(self.has(1, t, n, "sorted-blocks") for n in sizes)]
        if not sizes or not kinds:
            return
        most = max([n for n in sizes if n < BILLION] or sizes)    # 1 billion has its own chart
        passes = {n: self.passes(1, "values", n, "full-range") for n in sizes}
        draw_bars(self.charts, "types", f"{number(most)} random values", f"Average seconds with one thread, shorter is better",
                  [(TYPES[t], "", self.average(1, t, most, "full-range")) for t in kinds], self.one, "s", seconds)
        leads = [(number(n), {t: {d: self.lead(1, t, n, d) for d in DATA} for t in kinds}) for n in sizes]
        cells = [lead for _, rows in leads for m in rows.values() for lead in m.values()]
        ahead = sum(lead > 1 for lead in cells)
        draw_leads(self.charts, "leads", f"First in {'all ' if ahead == len(cells) else f'{ahead} of '}{len(cells)} comparisons",
                   "How many times as fast ThunderSort was as the better one of Google and Intel, with one thread" + GREY * (ahead < len(cells)), leads)

        columns = sizes + [BILLION] if BILLION not in sizes and self.has(1, "values", BILLION, "full-range") else sizes

        def lead_cells(t):
            result = []
            for n in columns:
                result.append(f"{self.lead(1, t, n, 'full-range'):.1f}×" if self.has(1, t, n, "full-range") else "not measured")
            return result
        self.tables["leads"] = table(["Type"] + [number(n) for n in columns], [[TYPES[t]] + lead_cells(t) for t in kinds])
        self.tables["random"] = table(["Type", "Input size"] + [self.one[s][0] for s in ONE],
                                      once([[TYPES[t], number(n)] + self.cells((1, t, n, "full-range")) for t in kinds for n in sizes]), 2)
        head = ["ThunderSort", "Google", "Intel"]
        for t in kinds:
            self.tables["time " + t] = table(["Input size", "Kind of data"] + head, [[number(n), DATA[d]] + self.cells((1, t, n, d)) for n in sizes for d in DATA], 2)
        wins = rounds = 0
        for n in sizes:
            for t in kinds:
                for d in DATA:
                    times = self.runs[1, t, n, d]
                    wins += sum(a < min(b, c) for a, b, c in zip(*(times[s] for s in ONE)))
                    rounds += passes[n]
        print(f"One thread: first in {ahead} of {len(cells)} averages, and in {wins} of {rounds} rounds; passes {passes}")

    def draw_growth(self):
        small = [n for n in self.sizes(1, "values") if n < MILLION]
        kinds = [t for t in PANELS if small and self.sizes(1, t)[0] == small[0]]
        if not kinds:
            return
        draw_panels(self.charts, "growth", f"From 16 to {number(self.sizes(1, 'values')[-1])} values", "Nanoseconds for each random value or pair with one thread, lower is better",
                    [(TYPES[t], sizes, {s: [self.average(1, t, n, "full-range")[s] * 1e9 / n for n in sizes] for s in ONE})
                     for t in kinds for sizes in [self.sizes(1, t)]], self.one, "ns")
        head = ["ThunderSort", "Google", "Intel"]
        for t in kinds:
            self.tables["small " + t] = table(["Input size"] + head, [[number(n)] + self.cells((1, t, n, "full-range"), lambda x, n=n: f"{x * 1e9 / n:.1f}") for n in small], 0)

    def draw_memory(self):
        kinds = [t for t in TYPES if any(k[0] == t for k in self.memory)]
        if not kinds:
            return
        most = {key: {s: max(m.values()) for s, m in sorts.items()} for key, sorts in self.memory.items()}
        sizes = {t: sorted(n for k, n in self.memory if k == t) for t in kinds}
        ours = max(m["thundersort"] for m in most.values())
        draw_panels(self.charts, "memory", "Less than 10 KB of additional memory" if ours < 10 else "Additional memory", "The most that any kind of data needed with one thread, in KB, lower is better",
                    [(TYPES[t], sizes[t], {s: [most[t, n][s] for n in sizes[t]] for s in ONE}) for t in PANELS if t in kinds], self.one, "KB", 10)

        def largest(t, low, high):
            group = [n for n in sizes[t] if low <= n < high]
            return [TYPES[t], f"{number(group[0])} to {number(group[-1])}"] + [f"{max(most[t, n][s] for n in group):.1f}" for s in ONE]
        names = ["ThunderSort", "Google", "Intel"]
        self.tables["memory"] = table(["Type", "Input size"] + names, once([largest(t, *limits) for t in kinds for limits in ((0, MILLION), (MILLION, 10 ** 12))]), 2)
        rows = []
        for t in kinds:
            for n in sizes[t]:
                ours = self.memory[t, n]["thundersort"]
                groups = (["full-range", "bell-curve", "skewed", "clusters"], ["nearly-sorted"], ["sorted-blocks", "2-blocks", "8-blocks"])
                rows.append([TYPES[t], number(n)] + [f"{max(ours[d] for d in group):.1f}" for group in groups] + [f"{most[t, n][s]:.1f}" for s in ONE[1:]])
        self.tables["memory of all"] = table(["Type", "Input size", "ThunderSort: no order", "Nearly sorted", "Ordered blocks", "Google", "Intel"], once(rows), 2)

    # A billion values

    def draw_billion(self):
        if not self.has(1, "values", BILLION, "full-range"):
            return
        times, passes = self.average(1, "values", BILLION, "full-range"), self.passes(1, "values", BILLION, "full-range")
        draw_race(self.charts, "billion-race", "1 billion numbers, one processor core", f"Seconds to sort 1,000,000,000 random integers, average of {passes} runs. The bars run in real time.",
                  times, self.one, [f"{self.lead(1, 'values', BILLION, 'full-range'):.1f}×", "as fast as the better one", "of Google and Intel"])
        groups = self.big_groups(1)
        head = ["ThunderSort", "Google", "Intel"]
        if len(groups) > 1:
            draw_bars(self.charts, "billion-types", "Numbers, and keys with row numbers", f"Seconds to sort 1 billion random values with one thread, average of {passes} runs, shorter is better", groups, self.one, "s", seconds)
        self.tables["billion types"] = table(["Type", "Input size"] + head + ["Lead"], [
            [TYPES[t], number(BILLION)] + self.cells((1, t, BILLION, "full-range")) + [f"{self.lead(1, t, BILLION, 'full-range'):.1f}×"] for t in TYPES if self.has(1, t, BILLION, "full-range")], 2)
        kinds = {d: self.runs[1, "values", BILLION, d] for d in DATA if self.has(1, "values", BILLION, d)}
        if len(kinds) == len(DATA):
            draw_bars(self.charts, "billion-kinds", "Six kinds of data", f"Seconds to sort 1 billion int values with one thread, average of {passes} runs, shorter is better",
                      [(DATA[d], "", self.average(1, "values", BILLION, d)) for d in kinds], self.one, "s", seconds)
            count = sum(len(v) for m in kinds.values() for v in m.values())
            draw_runs(self.charts, "billion-runs", f"All {count} runs", "Every dot is one sort of 1 billion int values, the first run at the top of each row. The numbers are the averages.",
                      {d: {s: m[s] for s in ONE} for d, m in kinds.items()}, self.one)
            self.tables["billion kinds"] = table(["Kind of data", "Input size"] + head + ["Lead"], [[DATA[d], number(BILLION)] + self.cells((1, "values", BILLION, d)) + [f"{self.lead(1, 'values', BILLION, d):.1f}×"] for d in kinds], 2)
        wins = {k: sum(a < min(b, c) for a, b, c in zip(*(m[s] for s in ONE))) for k, m in self.runs.items() if k[0] == 1 and k[2] == BILLION}
        print(f"1 billion values: first in {sum(wins.values())} of {sum(self.passes(*k) for k in wins)} rounds", {k[1:]: w for k, w in wins.items() if w < self.passes(*k)})

    def fill_more(self):
        """The tables with the data that only some types have"""
        for n, name, sorts in ((1, "more", ONE), (self.threads, "threads more", SEVERAL)):
            keys = [(n, t, s, d) for d in MORE for t in TYPES for s in self.sizes(n, t, d, self.more)]
            if n == 1 and name != "more" or not keys:
                continue
            sorts = [s for s in sorts if s in self.more[keys[0]]]
            times = {k: [mean(self.more[k][s]) for s in sorts] for k in keys}
            lead = {k: f"{min(v[1:] if n == 1 else v[1:2]) / v[0]:.1f}×" for k, v in times.items()}
            sizes = sorted({k[2] for k in keys})
            rows = [[MORE[d], TYPES[t]] + [lead.get((n, t, s, d), "not measured") for s in sizes] for d in MORE for t in TYPES if any((n, t, s, d) in lead for s in sizes)]
            self.tables[name] = table(["Kind of data", "Type"] + [number(s) for s in sizes], once(rows), 2)
            head = ["ThunderSort", "Google", "Intel"] if n == 1 else ["ThunderSort", "Intel", "ThunderSort, 1 thread"][:len(sorts)]
            self.tables[name + " time"] = table(["Kind of data", "Type", "Input size"] + head, once([[MORE[k[3]], TYPES[k[1]], number(k[2])] + bold([seconds(x) for x in times[k]], times[k]) for k in keys]), 3)

    def summarize(self):
        """The short table for the front page: only averages, and for each type the most random values"""
        rows = []
        for t in TYPES:
            if self.sizes(1, t):
                key = (1, t, self.largest(1, t), "full-range")
                times = self.average(*key)
                rows.append([TYPES[t], number(key[2])] + bold([seconds(x) for x in times.values()], list(times.values())) + [f"**{self.lead(*key):.1f}×**"])
        sizes = (MILLION, 10 * MILLION, 100 * MILLION, BILLION)
        self.tables["sizes"] = table(["Type", "One value or pair"] + [number(n) for n in sizes], [[TYPES[t], f"{BYTES[t]} bytes"] + [memory(n, t) for n in sizes] for t in TYPES])
        self.tables["summary"] = table(["Type", "Input size"] + [self.one[s][0] for s in ONE] + ["Faster than the better one"], rows, 2)

    # Several threads

    def draw_threads(self):
        n = self.threads
        if n == 1:
            return
        look, most = self.several, 100 * MILLION
        if self.has(n, "values", BILLION, "full-range"):
            times = self.average(n, "values", BILLION, "full-range")
            draw_race(self.charts, "billion-threads-race", f"1 billion numbers, {n} processor cores", f"Seconds to sort 1,000,000,000 random integers, average of {self.passes(n, 'values', BILLION, 'full-range')} runs. The bars run in real time.",
                      times, look, [f"{times['x86-simd'] / times['threads']:.1f}×", "as fast as Intel", "with the same threads"])
            one = (1, "values", BILLION, "full-range")
            if self.has(*one):
                place = f"with AVX-512 on {n} cores" if self.name else f"on a processor with {n} cores"
                note = f"Google vqsort is not in the race with {n} threads, because it sorts an array with one thread only."
                if self.name:  # One thread and several ones were measured on different servers.
                    note = "Google vqsort sorts an array with one thread only. The two races ran on two servers of the same type."
                draw_races(self.charts, "billion-overview", f"1 billion numbers in {times['threads']:.2f} seconds",
                           f"Average seconds to sort 1,000,000,000 int values{' ' if self.name else ', '}{place}. The bars run in real time.",
                           [(f"{n} threads", "Random values", f"{self.lead(n, *one[1:]):.1f}× as fast as Intel", {s: times[s] for s in ("threads", "x86-simd")}),
                            ("Only 1 thread", "Random values", f"{self.lead(*one):.1f}× as fast as the better one", self.average(*one))],
                           {**self.one, "threads": ("ThunderSort", "ours")}, note)
            groups, remark = self.big_groups(n), ""
            if self.name and all(self.has(1, t, BILLION, "full-range") for t in TYPES):  # One thread is from its own race.
                groups = [(TYPES[t], "", {**self.average(n, t, BILLION, "full-range"), "thundersort": self.average(1, t, BILLION, "full-range")["thundersort"]}) for t in TYPES]
                remark = f"The races with {n} threads and with 1 thread ran on two servers of the same type."
            if len(groups) > 1:
                draw_bars(self.charts, "billion-threads-types", "Numbers, and keys with row numbers", "Average seconds to sort 1 billion random values, shorter is better", groups, look, "s", seconds, remark)
        kinds = [t for t in TYPES if self.has(n, t, most, "full-range")]
        if len(kinds) > 1:
            draw_bars(self.charts, "threads-types", "Numbers, and keys with row numbers", "Average seconds to sort 100 million random values, shorter is better",
                      [(TYPES[t], "", self.average(n, t, most, "full-range")) for t in kinds], look, "s", seconds)
        full = [s for s in (MILLION, 10 * MILLION, most, BILLION) if all(self.has(n, t, s, d) for t in TYPES for d in DATA)]
        if not full and all(self.has(n, "values", most, d) for d in DATA):
            draw_bars(self.charts, "threads-kinds", "Six kinds of data", "Average seconds to sort 100 million int values, shorter is better",
                      [(DATA[d], "", self.average(n, "values", most, d)) for d in DATA], look, "s", seconds)
        if full:
            leads = [(number(s), {t: {d: self.lead(n, t, s, d) for d in DATA} for t in TYPES}) for s in full]
            cells = [lead for _, rows in leads for m in rows.values() for lead in m.values()]
            ahead = sum(lead > 1 for lead in cells)
            draw_leads(self.charts, "threads-leads", f"Faster than Intel in {'all ' if ahead == len(cells) else f'{ahead} of '}{len(cells)} comparisons",
                       f"How many times as fast ThunderSort was as x86-simd-sort, both with {n} threads" + GREY * (ahead < len(cells)), leads)
        slightly = [(MORE[d], TYPES[t], {s: mean(self.more[n, t, most, d][s]) for s in ("threads", "x86-simd")}) for d in list(MORE)[:2] for t in TYPES if (n, t, most, d) in self.more]
        if self.name and slightly:
            draw_bars(self.charts, "threads-more", "Slightly unsorted data", "Average seconds to sort 100 million values, shorter is better", slightly, look, "s", seconds)
        sizes = [s for s in self.sizes(n, "values") if s >= MILLION]
        if BILLION in sizes:
            growth = [self.average(n, "values", s, "full-range") for s in sizes]
            two = {"threads": ("ThunderSort", "ours"), "x86-simd": ("Intel x86-simd-sort", "x86-simd")}
            draw_panels(self.charts, "threads-speed", "More values", "Million random int values sorted in each second, higher is better", [
                (f"{number(sizes[0])} to {number(sizes[-1])} values with {n} threads", sizes, {s: [k / t[s] / 1e6 for k, t in zip(sizes, growth)] for s in two})], two, "million per second")
        # Not every race with several threads also has ThunderSort with one thread.
        alone = all("thundersort" in times for key, times in self.runs.items() if key[0] == n)
        head = ["ThunderSort", "Intel"] + ["ThunderSort, 1 thread"] * alone + ["Compared with Intel"]

        def row(t, s, d):
            return self.cells((n, t, s, d)) + [f"{self.lead(n, t, s, d):.1f}×"]
        self.tables["threads kinds"] = table(["Input size", "Kind of data"] + head, [[number(s), DATA[d]] + row("values", s, d) for s in sizes for d in DATA if s < BILLION and self.has(n, "values", s, d)], 2)
        for t in TYPES:
            self.tables["threads time " + t] = table(["Input size", "Kind of data"] + head, [[number(s), DATA[d]] + row(t, s, d) for s in self.sizes(n, t) if s <= BILLION for d in DATA if self.has(n, t, s, d)], 2)
        common = [s for s in sizes if all(self.has(n, t, s, "full-range") for t in TYPES)]
        self.tables["threads leads"] = table(["Type"] + [number(s) for s in common], [[TYPES[t]] + [f"{self.lead(n, t, s, 'full-range'):.1f}×" for s in common] for t in TYPES])
        for name, size in (("threads types", most), ("billion threads", BILLION)):
            self.tables[name] = table(["Type", "Input size"] + head, [[TYPES[t], number(size)] + row(t, size, "full-range") for t in TYPES if self.has(n, t, size, "full-range")], 2)
        for size in sorted({k[2] for k in self.runs if k[0] == n}):
            pairs = [p for k, m in self.runs.items() if k[0] == n and k[2] == size for p in zip(m["threads"], m["x86-simd"])]
            print(f"{n} threads, {number(size)}: faster than Intel in {sum(a < b for a, b in pairs)} of {len(pairs)} rounds")


def compare(charts, avx2, avx512):
    """ThunderSort on both servers of the published reports, with 1 billion random values"""
    look = {"avx512": ("AVX-512, Intel Xeon Platinum 8488C", "ours"), "avx2": ("AVX2, Intel Xeon E5-2686 v4", "avx2")}
    groups, rows, threads = [], [], avx512.threads
    for n, sort in ((threads, "threads"), (1, "thundersort")):
        for t in TYPES:
            times = {name: report.average(n, t, BILLION, "full-range")[sort] for name, report in (("avx512", avx512), ("avx2", avx2))}
            lead = times["avx2"] / times["avx512"]
            rows.append([f"{n} thread{'s' * (n > 1)}", TYPES[t]] + bold([seconds(times[s]) for s in ("avx2", "avx512")], [times["avx2"], times["avx512"]]) + [f"{lead:.1f}×"])
            if n > 1:
                groups.append((TYPES[t], f"{lead:.1f}× as fast", times))
    draw_bars(charts, "avx2-avx512", "ThunderSort with AVX2 and with AVX-512", f"Average seconds to sort 1 billion random values with {threads} threads, shorter is better", groups, look, "s", seconds)
    return table(["Threads", "Type", "AVX2", "AVX-512", "AVX-512 compared with AVX2"], once(rows), 2)


# What report.md has, for each headline: the charts and the tables
SECTIONS = [
    ("One thread", ["charts/leads", "charts/types"], ["leads", "random"]),
    ("One thread, all kinds of data", [], ["time " + t for t in TYPES]),
    ("One thread, slightly unsorted data and special keys", [], ["more", "more time"]),
    ("Additional memory", ["charts/memory"], ["memory"]),
    ("Several threads", ["charts/threads-leads", "charts/threads-types"], ["threads types"]),
    ("Several threads, all kinds of data", [], ["threads time " + t for t in TYPES]),
    ("Several threads, slightly unsorted data and special keys", [], ["threads more", "threads more time"]),
    ("1 billion values, one thread", ["charts/billion-types", "charts/billion-kinds"], ["billion types", "billion kinds"]),
    ("1 billion values, several threads", ["charts/billion-overview", "charts/billion-threads-types"], ["billion threads"]),
]


def write_report(folder, report):
    """All charts and tables of a new race in one file"""
    counts = sorted({len(v) for times in report.runs.values() for v in times.values()})
    lines = ["# Results of the race", f"All times are the average seconds of {' to '.join(map(str, dict.fromkeys((counts[0], counts[-1]))))} runs, less is better."]
    path = os.path.join(folder, "machine.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            lines.append("```\n" + file.read().strip() + "\n```")
    for headline, charts, names in SECTIONS:
        parts = [f"![{chart.split('/')[-1]}]({chart}-light.svg)" for chart in charts if os.path.exists(os.path.join(folder, chart + "-light.svg"))]
        for name in names:
            text = report.tables.get(name, "")
            if text.count("\n") > 1:  # More than the head
                if "time " in name:
                    parts.append(f"**{TYPES[name.split('time ')[1]]}**")
                parts.append(text)
        lines += ["## " + headline] + parts if parts else []
    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as file:
        file.write("\n\n".join(lines) + "\n")


def fill_tables(path, tables):
    with open(path, encoding="utf-8") as file:
        text = file.read()

    def replace(match):
        name = match.group(1)
        if name not in tables:
            print(f"{path}: there is nothing to fill the table \"{name}\"")
            return match.group(0)
        return f"<!-- table {name} -->\n{tables[name]}\n<!-- end -->"
    new = re.sub(r"<!-- table (.+?) -->\n.*?<!-- end -->", replace, text, flags=re.S)
    if new != text:
        with open(path, "w", encoding="utf-8") as file:
            file.write(new)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else ""
    published = os.path.isdir(os.path.join(folder, "data"))
    races = [("", folder, os.path.join(folder, "charts"))]
    if published:
        races = [(name, os.path.join(folder, "data", version), os.path.join(folder, "charts", version)) for version, name in (("avx2", ""), ("avx512", "avx512 "))]
    if not folder or not all(os.path.exists(os.path.join(data, "runs.csv")) for _, data, _ in races):
        sys.exit(f"Usage: {sys.argv[0]} FOLDER [README.md ...], with a FOLDER that has a runs.csv, or \"benchmarks\" for the published reports")
    tables, reports = {}, []
    for name, data, charts in races:
        print(data)
        report = Report(data, charts, name)
        report.draw_one_thread()
        report.draw_growth()
        report.draw_memory()
        report.draw_billion()
        report.draw_threads()
        report.fill_more()
        report.summarize()
        tables.update({name + key: text for key, text in report.tables.items()})
        reports.append(report)
    if published:
        tables["compared"] = compare(os.path.join(folder, "charts"), *reports)
    else:
        write_report(folder, report)
    for path in sys.argv[2:] + (sorted(glob.glob(os.path.join(folder, "*.md"))) if published else []):
        fill_tables(path, tables)


if __name__ == "__main__":
    main()
