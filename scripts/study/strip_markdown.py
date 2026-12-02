"""Remove markdown formatting from a text, keeping its words and paragraph breaks.

Used so participants see plain text, and so detector scores can't hinge on formatting
(68% of the AI texts in test.csv carry markdown, most human texts don't). Applied to
human and AI texts alike.

    python scripts/study/strip_markdown.py      # prints before/after examples from data/test.csv
"""

import re

# Markers only count when they sit at word edges, so censored words ("f**k") and
# arithmetic ("2*3*4") are left alone.
_RULES = [
    (re.compile(r"(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$"), ""),                    # horizontal rules
    (re.compile(r"(?m)^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$"), ""),  # table separator rows
    (re.compile(r"(?m)^[ \t]*\|(.*)\|[ \t]*$"),                                         # table rows -> "a; b; c"
     lambda m: "; ".join(c.strip() for c in m.group(1).split("|") if c.strip())),
    (re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+(.*?)[ \t]*#*[ \t]*$"), r"\1"),                # headings
    (re.compile(r"(?m)^[ \t]{0,3}>[ \t]?"), ""),                                       # blockquotes
    (re.compile(r"(?m)^[ \t]*[-*+\u2022][ \t]+"), ""),                                # bullet markers
    (re.compile(r"(?m)^[ \t]*\d+[.)][ \t]+"), ""),                                     # numbered-list markers
    (re.compile(r"!?\[([^\]]+)\]\([^)]*\)"), r"\1"),                             # links / images -> their text
    (re.compile(r"(?<![\w*])(\*\*|__)(?=\S)(.+?)(?<=\S)\1(?![\w*])", re.S), r"\2"),  # bold
    (re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])"), r"\1"),  # *italic*
    (re.compile(r"(?<![\w_])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?![\w_])"), r"\1"),     # _italic_
    (re.compile(r"(?<!`)`([^`\n]+)`(?!`)"), r"\1"),                              # `code` (leaves ``quotes'')
    (re.compile(r"\\([*_#`>\[\]()-])"), r"\1"),                                  # escaped characters
]


def tidy(text: str) -> str:
    """Whitespace normalization only: trailing spaces off, at most one blank line in a row."""
    text = re.sub(r"[ \t]+$", "", str(text), flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def strip_markdown(text: str) -> str:
    text = str(text)
    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    return tidy(text)


def has_markdown(text: str) -> bool:
    return strip_markdown(text) != tidy(text)


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/test.csv")
    df = df[df["source"] != "enron"]
    flags = df["text"].map(has_markdown)
    print(pd.crosstab(df["text_type"], flags, margins=True).rename(columns={True: "markdown", False: "plain"}))
    for t in ["ai_generated", "human_written"]:
        ex = df[(df["text_type"] == t) & flags].iloc[0]["text"]
        print(f"\n===== {t}: BEFORE =====\n{ex[:600]}\n----- AFTER -----\n{strip_markdown(ex)[:600]}")
