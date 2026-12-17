"""公式の Word (docx) を取り込み、条ごとのチャンク (data/chunks.jsonl) を作る。

文書の形 (令和7年12月版で確かめた事実):
- 規程例の各条は 1 つの表 (枠) に入っている。枠の先頭の段落が「（見出し）」
- 第1〜12条は条番号が Word の自動採番で、本文の文字に「第N条」が無い。第13条以降は文字で入っている
- 枠の後ろに「【第N条 見出し】」の解説が続く (解説の見出しの文字は「見出し】」だけ)
- 第19・20・22・51条には、解説の中に別の規程例 ([例２] など) の枠がある。同じ条番号の 2 つ目以降は別例として扱う
- 目次の「第N条（見出し）」を正として、本文から取り出した 1〜70 条と突き合わせる
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

PAGE_URL = "https://www.mhlw.go.jp/stf/seisakunitsuite/bunya/koyou_roudou/roudoukijun/zigyonushi/model/index.html"
SOURCE_URL = "https://www.mhlw.go.jp/content/001620506.docx"
SOURCE_SHA256 = "837afe0192bc786686ede61d59e73cc8956d5e5b87889f0ea7219644cbb36a2d"
EDITION = "令和7年12月版"
ARTICLE_COUNT = 70
# 目次と本文で見出しが食い違う条 (公式の文書の側の食い違い。本文の見出しを正にする)
KNOWN_TOC_TITLE_DIFFS = frozenset({21, 22, 28, 62})

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / ".cache" / "source" / "model_shugyokisoku.docx"
DEFAULT_OUT = ROOT / "data" / "chunks.jsonl"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_CHUNK_CHARS = 700  # 解説と「はじめに」を切る長さの目安 (段落の切れ目で切る)
MAX_RULE_CHARS = 1500  # 規程例の条はこれを超えた時だけ項の切れ目で切る


@dataclass
class Chunk:
    id: str
    kind: str  # rule | variant | commentary | intro | supplement
    article_no: int | None
    variant: str | None
    chapter: str | None
    title: str
    label: str
    text: str


# ---------------------------------------------------------------- 取得


def fetch_source(dest: Path = DEFAULT_SOURCE) -> Path:
    """docx を落として sha256 を照合する。手元に同じ物があれば落とさない。"""
    if dest.exists() and _sha256(dest) == SOURCE_SHA256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = httpx.get(SOURCE_URL, follow_redirects=True, timeout=60, headers={"User-Agent": "kisoku-qa/0.1"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    got = _sha256(dest)
    if got != SOURCE_SHA256:
        raise RuntimeError(f"sha256 が一致しません (配布物が更新された可能性): {got}")
    return dest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- docx の読み方


def _style(p: ET.Element) -> str | None:
    ps = p.find(f"{W}pPr/{W}pStyle")
    return ps.get(f"{W}val") if ps is not None else None


def _ptext(p: ET.Element) -> str:
    """段落の文字。テキストボックス (図の中の文字。Choice と Fallback で二重に入る) は読まない。"""
    out: list[str] = []

    def walk(el: ET.Element) -> None:
        for child in el:
            if child.tag == f"{W}txbxContent":
                continue
            if child.tag == f"{W}t":
                out.append(child.text or "")
            elif child.tag == f"{W}tab":
                out.append("　")
            walk(child)

    walk(p)
    return "".join(out)


def _block_lines(container: ET.Element) -> list[str]:
    """段落と表を上から順に行にする。表は行ごとに「セル｜セル」にして行と列の対応を残す。"""
    lines: list[str] = []
    for child in container:
        if child.tag == f"{W}p":
            lines.append(_ptext(child))
        elif child.tag == f"{W}tbl":
            lines.extend(_table_lines(child))
        elif child.tag == f"{W}sdt":
            content = child.find(f"{W}sdtContent")
            if content is not None:
                lines.extend(_block_lines(content))
    return lines


def _table_lines(tbl: ET.Element) -> list[str]:
    lines: list[str] = []
    for tr in tbl.findall(f"{W}tr"):
        cells = [_block_lines(tc) for tc in tr.findall(f"{W}tc")]
        filled = [c for c in cells if any(s.strip() for s in c)]
        if len(filled) <= 1:
            lines.extend(filled[0] if filled else [])
        else:
            lines.append("｜".join(" ".join(s.strip() for s in c if s.strip()) for c in filled))
    return lines


def _clean(lines: list[str]) -> list[str]:
    return [s.rstrip() for s in lines if s.strip()]


def _nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip()


_TITLE = re.compile(r"^[（(](.+?)[）)]$")
_ARTICLE_HEAD = re.compile(r"^第\s*(\d+)\s*条")
_TOC_LINE = re.compile(r"^第(\d+)条[（(](.+?)[）)]")
_EXAMPLE = re.compile(r"^[\[［〔]例[0-9０-９]+[\]］〕](?!は)")  # 「〔例２〕は、…」の説明文は除く


def _box_info(tbl: ET.Element) -> tuple[str, int | None, bool, list[str]] | None:
    """規程例の枠なら (見出し, 文字の条番号, 自動採番の段落があるか, 本文の行) を返す。"""
    lines = _clean(_table_lines(tbl))
    if not lines:
        return None
    m = _TITLE.match(lines[0].strip())
    if not m:
        return None
    body = lines[1:]
    explicit = None
    if body:
        h = _ARTICLE_HEAD.match(_nfkc(body[0]))
        explicit = int(h.group(1)) if h else None
    auto = any(_style(p) == "2" for p in tbl.iter(f"{W}p"))
    return m.group(1), explicit, auto, body


# ---------------------------------------------------------------- 切り方


def _split(lines: list[str], limit: int, boundary: re.Pattern[str] | None = None) -> list[list[str]]:
    """行を limit 文字ほどの塊に分ける。boundary があればその行の前でだけ切る。"""
    parts: list[list[str]] = [[]]
    size = 0
    for line in lines:
        can_cut = boundary is None or boundary.match(line.strip())
        if parts[-1] and size + len(line) > limit and can_cut:
            parts.append([])
            size = 0
        parts[-1].append(line)
        size += len(line)
    return [p for p in parts if p]


_KOU = re.compile(r"^[２-９0-9０-９]+\s*[　 ]")  # 第2項以降の頭 (「２　…」)


def _rule_chunks(base: str, kind: str, no: int, variant: str | None, chapter: str | None,
                 title: str, label: str, body: list[str]) -> list[Chunk]:
    groups = _split(body, MAX_RULE_CHARS, _KOU) if sum(map(len, body)) > MAX_RULE_CHARS else [body]
    return [
        Chunk(f"{base}-r{i}", kind, no, variant, chapter, title, label, "\n".join(g))
        for i, g in enumerate(groups, 1)
    ]


# ---------------------------------------------------------------- 本体


def parse(docx: Path) -> list[Chunk]:
    """docx から全チャンクを作る。目次と突き合わせて条が欠けたら例外。"""
    with zipfile.ZipFile(docx) as z:
        body = ET.fromstring(z.read("word/document.xml")).find(f"{W}body")
    assert body is not None
    elements = list(body)

    toc: dict[int, str] = {}
    intro: list[tuple[str, list[str]]] = []  # (節の見出し, 行)
    chunks: list[Chunk] = []
    chapter: str | None = None
    chapter_no = 0
    current: int = 0  # 今いる本則の条番号
    variant_count: dict[int, int] = {}
    titles: dict[int, str] = {}  # 本則の条番号 → 本文の見出し
    commentary: list[str] = []
    chapter_note: list[str] = []
    last_example = ""  # 直前に出た「[例２] …」の段落 (別例の枠の名前に使う)
    phase = "cover"  # cover → intro → toc → body

    def flush_commentary() -> None:
        nonlocal commentary
        lines = _clean(commentary)
        if current and lines:
            title = titles.get(current, "")
            for i, g in enumerate(_split(lines, MAX_CHUNK_CHARS), 1):
                chunks.append(Chunk(f"art-{current:03d}-c{i}", "commentary", current, None, chapter, title,
                                    f"第{current}条（{title}）の解説", "\n".join(g)))
        commentary = []

    def flush_chapter_note() -> None:
        nonlocal chapter_note
        lines = _clean(chapter_note)
        if lines and chapter:
            chunks.append(Chunk(f"ch-{chapter_no:02d}-note", "commentary", None, None, chapter, chapter,
                                f"{chapter}（章の説明）", "\n".join(lines)))
        chapter_note = []

    for el in elements:
        if el.tag == f"{W}p":
            text = _ptext(el)
            style = _style(el)
            stripped = text.strip()
            if phase == "cover" and stripped == "はじめに":
                phase = "intro"
                continue
            if phase in ("intro", "toc") and stripped.replace("　", "") == "目次":
                phase = "toc"
                continue
            if phase == "intro":
                if style == "n1" and stripped:
                    intro.append((stripped, []))
                elif intro:
                    intro[-1][1].append(text)
                continue
            if phase == "toc":
                m = _TOC_LINE.match(_nfkc(text).replace(" ", ""))
                if m and int(m.group(1)) not in toc:
                    toc[int(m.group(1))] = m.group(2)
                if style == "1":
                    phase = "body"
                else:
                    continue
            if phase != "body":
                continue
            if style == "1":  # 章の見出し
                flush_commentary()
                flush_chapter_note()
                chapter_no += 1
                chapter = f"第{chapter_no}章 {stripped}"
                continue
            if style == "3":  # 解説の見出し (「見出し】」だけの文字)
                continue
            if _EXAMPLE.match(stripped):
                last_example = stripped
            # 章の見出しの直後で、まだその章の最初の条が始まっていない間は章の説明
            if _chapter_open(chunks, chapter):
                chapter_note.append(text)
            else:
                commentary.append(text)
            continue

        if el.tag != f"{W}tbl" or phase != "body":
            if el.tag == f"{W}tbl" and phase == "intro" and intro:
                intro[-1][1].extend(_table_lines(el))
            continue

        info = _box_info(el)
        lines = _clean(_table_lines(el))
        if lines and _nfkc(lines[0]).replace(" ", "").startswith("附則"):
            flush_commentary()
            body_lines = lines[1:]
            title = "施行期日"
            if body_lines and _TITLE.match(body_lines[0].strip()):
                title = _TITLE.match(body_lines[0].strip()).group(1)
                body_lines = body_lines[1:]
            chunks.append(Chunk("suppl-001", "supplement", None, None, None, title, f"附則（{title}）",
                                "\n".join(body_lines)))
            current = 0
            continue
        if info is None or (info[1] is None and not info[2]):
            # 規程例の枠ではない表 (解説の中の表・「（参考）」の枠)
            (chapter_note if _chapter_open(chunks, chapter) else commentary).extend(_table_lines(el))
            continue

        title, explicit, _auto, body_lines = info
        no = explicit if explicit is not None else current + 1
        if no == current + 1:  # 新しい本則の条
            flush_commentary()
            flush_chapter_note()
            current = no
            titles[no] = title
            chunks.extend(_rule_chunks(f"art-{no:03d}", "rule", no, None, chapter, title,
                                       f"第{no}条（{title}）", body_lines))
        else:  # 解説の中の別の規程例
            variant_count[no] = variant_count.get(no, 1) + 1
            v = f"v{variant_count[no]}"
            example = last_example or "別の規程例"
            chunks.extend(_rule_chunks(f"art-{no:03d}-{v}", "variant", no, v, chapter, title,
                                       f"第{no}条（{title}）〔{_example_name(example)}〕", body_lines))
    flush_commentary()

    for i, (head, lines) in enumerate(intro, 1):
        for j, g in enumerate(_split(_clean(lines), MAX_CHUNK_CHARS), 1):
            chunks.append(Chunk(f"intro-{i}-{j}", "intro", None, None, None, head,
                                f"はじめに {_nfkc(head)}", "\n".join(g)))

    _check(chunks, toc)
    return chunks


def _example_name(paragraph: str) -> str:
    """「〔例２〕１か月単位の…」→「例2 1か月単位の…」"""
    return re.sub(r"^[\[(〔]\s*(例\d+)\s*[\])〕]\s*", r"\1 ", _nfkc(paragraph))


def _chapter_open(chunks: list[Chunk], chapter: str | None) -> bool:
    """この章で、まだ規程例の条が 1 つも出ていなければ True (章の説明を集めている最中)。"""
    return chapter is not None and not any(c.chapter == chapter and c.kind == "rule" for c in chunks)


def _check(chunks: list[Chunk], toc: dict[int, str]) -> None:
    """目次の 1〜70 条と、本文から取り出した本則の条が一致するかを確かめる。"""
    rules: dict[int, str] = {}
    for c in chunks:
        if c.kind == "rule" and c.article_no is not None:
            rules.setdefault(c.article_no, c.title)
    expected = list(range(1, ARTICLE_COUNT + 1))
    if sorted(toc) != expected:
        raise ValueError(f"目次の条番号が 1〜{ARTICLE_COUNT} になっていません: {sorted(toc)}")
    if sorted(rules) != expected:
        missing = sorted(set(expected) - set(rules))
        raise ValueError(f"本文から取り出せなかった条: {missing}")
    diff = {n: (toc[n], rules[n]) for n in expected if _nfkc(toc[n]) != _nfkc(rules[n])}
    if set(diff) != KNOWN_TOC_TITLE_DIFFS:
        raise ValueError(f"目次と本文で見出しが違う条が想定と違います: {diff}")
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("チャンクの id が重複しています")


def write_jsonl(chunks: list[Chunk], out: Path = DEFAULT_OUT) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path = DEFAULT_OUT) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def main(source: Path | None = None) -> None:
    src = source or fetch_source()
    chunks = parse(src)
    write_jsonl(chunks)
    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    print(f"{len(chunks)} chunks -> {DEFAULT_OUT.relative_to(ROOT)} {kinds}")


if __name__ == "__main__":
    main()
