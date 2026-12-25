"""app/frontend.py の内容から、GitHub Pages 用の静的ページ docs/index.html を作る。

保存済みの出力だけを使い、モデルは読み込まない。

    python scripts/build_site.py
"""

from __future__ import annotations

from contextlib import contextmanager
import html
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
logging.disable(logging.WARNING)

from app import frontend  # noqa: E402

SITE = ROOT / "docs"
CASE, PAIR = "ケース", "比較する組"
TAB_END = "<!--tab-end-->"
COLORS = ("#2f9bd6", "#e0588f")


def inline(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text, quote=False))
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)


def markdown(text: str) -> str:
    """このページで使う段落、箇条書き、番号付きリストだけを変換する"""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines()]
        for tag, pattern in (("ul", r"- "), ("ol", r"\d+\. ")):
            if all(re.match(pattern, line) for line in lines):
                items = "".join(f"<li>{inline(re.sub(pattern, '', line, count=1))}</li>" for line in lines)
                out.append(f"<{tag}>{items}</{tag}>")
                break
        else:
            out.append(f"<p>{inline(' '.join(lines))}</p>")
    return f'<div class="md">{"".join(out)}</div>'


def line_chart(series: list[tuple[str, list[tuple[float, float]], bool]], y_title: str,
               y_ticks: list[float], x_ticks: list[int]) -> str:
    """折れ線グラフを SVG にする。点に重ねると値が出る"""
    width, height, left, right, top, bottom = 640, 340, 58, 16, 16, 58
    x_max, y_min, y_max = x_ticks[-1], y_ticks[0], y_ticks[-1]

    def x(value: float) -> float:
        return left + value / x_max * (width - left - right)

    def y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * (height - top - bottom)

    parts = [f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
             f'<text x="{left - 10}" y="{y(t) + 4:.1f}" text-anchor="end">{t:.1f}</text>' for t in y_ticks]
    parts += [f'<text x="{x(t):.1f}" y="{height - bottom + 22}" text-anchor="middle">{t}</text>' for t in x_ticks]
    parts.append(f'<text x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle">Step</text>'
                 f'<text transform="translate(14 {(top + height - bottom) / 2}) rotate(-90)" text-anchor="middle">{y_title}</text>')
    for color, (name, points, dots) in zip(COLORS, series):
        path = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for a, b in points:
            mark = f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="5" fill="{color}" class="dot"/>' if dots else ""
            parts.append(f'<g class="point">{mark}<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="11" fill="transparent"/>'
                         f"<title>{name}\nStep {a:g}: {b:.3f}</title></g>")
    legend = "".join(f'<span><i style="background:{color}"></i>{name}</span>' for color, (name, *_) in zip(COLORS, series))
    label = "、".join(name for name, *_ in series)
    return (f'<div class="chart"><div class="legend">{legend}</div>'
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{label} の折れ線グラフ">{"".join(parts)}</svg></div>')


def sft_chart(curves: dict) -> str:
    return line_chart([
        ("Train Loss", [(r["step"], r["loss"]) for r in curves["sft_train"]], False),
        ("Val Loss（検証データ）", [(1, 1.343)] + [(r["step"], r["eval_loss"]) for r in curves["sft_eval"]], True),
    ], "Loss", [0.6, 0.8, 1.0, 1.2, 1.4], [0, 10, 20, 30, 42])


def dpo_chart(curves: dict) -> str:
    return line_chart([
        (name, [(r["step"], r["rewards/margins"]) for r in curves[key]], True)
        for name, key in (("beta=0.1（採用）", "dpo01_train"), ("beta=0.05（比較）", "dpo005_train"))
    ], "Rewards Margin", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5], [0, 7, 14, 21, 28])


class Page:
    """frontend.py が使う Streamlit の表示関数を、HTML の書き出しに置き換える"""

    def __init__(self) -> None:
        self.stack: list[list[str]] = [[]]
        self.pick = {CASE: 0, PAIR: 0}
        self.options: dict[str, list[str]] = {}
        self.tab_groups = 0

    def add(self, markup: str) -> None:
        self.stack[-1].append(markup)

    @contextmanager
    def capture(self):
        self.stack.append([])
        yield self.stack[-1]
        self.stack.pop()

    def markdown(self, text: str, unsafe_allow_html: bool = False) -> None:
        self.add(text if unsafe_allow_html else markdown(text))

    def caption(self, text: str) -> None:
        self.add(f'<p class="caption">{inline(text)}</p>')

    def code(self, text: str, language: str | None = None) -> None:
        self.add(f'<pre tabindex="0"><code>{html.escape(text)}</code></pre>')

    def altair_chart(self, chart: str, **_) -> None:
        self.add(chart)

    def write(self, _text: str) -> None:
        pass

    def toggle(self, _label: str, value: bool = False, **_) -> bool:
        return value

    def selectbox(self, label: str, options: list[str], **_) -> str:
        if label not in self.pick:
            return options[0]
        self.options[label] = options
        self.add(f"<!--select:{label}-->")
        return options[self.pick[label]]

    @contextmanager
    def expander(self, label: str):
        with self.capture() as body:
            yield
        self.add(f'<details><summary>{html.escape(label)}</summary>{"".join(body)}</details>')

    def columns(self, spec, **_) -> list:
        ratios = [1] * spec if isinstance(spec, int) else spec
        bodies: list[str] = []

        @contextmanager
        def column():
            with self.capture() as body:
                yield
            bodies.append("".join(body))
            if len(bodies) == len(ratios):
                if any("<!--select:" in item for item in bodies):
                    self.add("".join(bodies))
                else:
                    grid = " ".join(f"minmax(0, {ratio}fr)" for ratio in ratios)
                    self.add(f'<div class="split" style="--cols:{grid}">' + "".join(f"<div>{b}</div>" for b in bodies) + "</div>")

        return [column() for _ in ratios]

    def tabs(self, labels: list[str]) -> list:
        self.tab_groups += 1
        group, bodies = f"tabs{self.tab_groups}", []

        @contextmanager
        def tab():
            with self.capture() as body:
                yield
            bodies.append("".join(body))
            if len(bodies) == len(labels):
                buttons = "".join(
                    f'<button type="button" role="tab" id="{group}-t{i}" aria-controls="{group}-p{i}" '
                    f'aria-selected="{str(i == 0).lower()}" tabindex="{0 if i == 0 else -1}">{label}</button>'
                    for i, label in enumerate(labels))
                panels = "".join(
                    f'<div role="tabpanel" id="{group}-p{i}" aria-labelledby="{group}-t{i}"{"" if i == 0 else " hidden"}>{b}{TAB_END}</div>'
                    for i, b in enumerate(bodies))
                self.add(f'<div class="tabs"><div role="tablist">{buttons}</div>{panels}</div>')

        return [tab() for _ in labels]


def render(function, *args, **picks) -> tuple[str, Page]:
    page = Page()
    page.pick.update(picks)
    frontend.st = page
    function(*args)
    return "".join(page.stack[0]), page


def with_choices(function, *args, label: str, name: str, end: str = "") -> str:
    """選択肢ごとに書き出し、選択欄の後だけを切り替えられるようにまとめる"""
    marker = f"<!--select:{label}-->"
    first, page = render(function, *args)
    options = page.options[label]
    head = first.split(marker)[0]
    bodies, tail = [], ""
    for index in range(len(options)):
        body = render(function, *args, **{label: index})[0].split(marker)[1]
        if end:
            body, tail = body.split(end, 1)
        bodies.append(f'<div data-choice="{index}"{"" if index == 0 else " hidden"}>{body}</div>')
    choices = "".join(f'<option value="{i}">{html.escape(option)}</option>' for i, option in enumerate(options))
    return (f'{head}<label class="choice">{label}<select data-choices="{name}">{choices}</select></label>'
            f'<div id="{name}">{"".join(bodies)}</div>{tail}')


def build() -> str:
    frontend.render_sft_altair_chart = sft_chart
    frontend.render_dpo_altair_chart = dpo_chart
    cases = frontend.load_showcase_cases()

    evaluation = with_choices(frontend.render_evaluation, label=PAIR, name="pairs", end=TAB_END)
    evaluation = evaluation.replace("tabs1", "tabs2")
    showcase = with_choices(frontend.render_showcase, cases, label=CASE, name="cases")
    frontend.render_showcase = lambda _cases: frontend.st.add(showcase)
    frontend.render_evaluation = lambda: frontend.st.add(evaluation)

    masthead, _ = render(frontend.render_masthead, "about", "#")
    sections = [
        f'<section data-page="{key}"{"" if key == "about" else " hidden"}>{render(function, cases)[0]}</section>'
        for key, (_, function) in frontend.PAGES.items()
    ]
    body = "\n".join([masthead, *sections]).replace(TAB_END, "").replace(' target="_self"', "")
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HR-Feedback-Align | 人事評価コメントの追加学習</title>
<meta name="description" content="人事評価メモの決めつけを減らし、事実に基づくコメントに直す 3B モデルの追加学習と評価。">
<link rel="icon" href="data:,">
<link rel="stylesheet" href="style.css">
<script src="site.js" defer></script>
</head>
<body>
<main class="block-container">
{body}
</main>
</body>
</html>
"""


def stylesheet() -> str:
    source = (ROOT / "app" / "frontend.py").read_text(encoding="utf-8")
    shared = source.split("<style>", 1)[1].split("</style>", 1)[0]
    # Streamlit の部品だけに効く指定は使わない
    lines = [line[4:] if line.startswith("    ") else line for line in shared.splitlines()
             if "data-testid" not in line and "stTabs" not in line and "display: none; }" not in line]
    return "\n".join(lines).strip() + "\n\n" + (ROOT / "scripts" / "site.css").read_text(encoding="utf-8")


if __name__ == "__main__":
    (SITE / "index.html").write_text(build(), encoding="utf-8", newline="\n")
    (SITE / "style.css").write_text(stylesheet(), encoding="utf-8", newline="\n")
    print(f"docs/index.html: {(SITE / 'index.html').stat().st_size / 1024:.0f} KB")
