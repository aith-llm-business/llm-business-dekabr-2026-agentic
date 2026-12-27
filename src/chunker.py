"""Разбиение Markdown-документов на логические фрагменты.

Стратегия:
1. Документ режется по заголовкам второго и третьего уровня (``##``, ``###``).
   В проектных документах корпуса именно эти заголовки отделяют задачи
   (``## TASK-002 — ...``), дни хронологии, пункты протокола, риски.
   Поэтому описание задачи, её срок и договорённость остаются в одном фрагменте.
2. Шапка документа (заголовок ``#`` и метаданные до первого ``##``) —
   отдельный фрагмент: там даты среза, ответственные, статусы.
3. Если раздел длиннее ``max_chars``, он делится по пустым строкам на блоки
   (абзац, список, таблица) — блок никогда не разрывается посередине,
   поэтому строка таблицы или пункт списка не отрывается от своего срока.
4. Для поиска к тексту фрагмента добавляется «путь заголовков»
   (название документа › раздел › подраздел): короткий раздел вроде
   «## 15 декабря» без него теряет смысл.

ID фрагмента: ``<имя файла без .md>#<порядковый номер>``, например
``tasks#03``. Нумерация детерминирована при неизменных документах.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .document_loader import Document

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
DEFAULT_MAX_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    heading_path: tuple[str, ...]
    text: str  # текст фрагмента, как в документе (с заголовком раздела)
    position: int = 0  # порядковый номер в документе
    search_metadata: str = ""  # метаданные шапки только для поиска

    @property
    def section(self) -> str:
        return " › ".join(self.heading_path)

    @property
    def search_text(self) -> str:
        """Текст для индексации: путь заголовков + содержимое."""
        return f"{self.section}\n{self.search_metadata}\n{self.text}"


@dataclass
class _Section:
    path: tuple[str, ...]
    lines: list[str] = field(default_factory=list)


def _split_sections(text: str) -> list[_Section]:
    title = ""
    path: list[str] = []  # заголовки уровней 2..3 (path[0] — ##, path[1] — ###)
    sections: list[_Section] = [_Section(path=())]
    in_code = False

    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING_RE.match(line)
        if m:
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and not title:
                title = heading
                sections[0].lines.append(line)
                continue
            if level in (2, 3):
                if level == 2:
                    path = [heading]
                else:
                    path = (path[:1] if path else [""]) + [heading]
                sections.append(_Section(path=tuple(p for p in path if p), lines=[line]))
                continue
        sections[-1].lines.append(line)

    for s in sections:
        s.path = ((title,) if title else ()) + s.path
    return sections


def _has_body(lines: list[str]) -> bool:
    """Есть ли в разделе что-то кроме заголовков и разделителей."""
    for line in lines:
        stripped = line.strip()
        if stripped and not HEADING_RE.match(stripped) and stripped != "---":
            return True
    return False


def _split_table(block: str, max_chars: int) -> list[str]:
    """Делит слишком длинную таблицу по строкам, повторяя шапку в каждой части.

    Строка таблицы (одна задача / один документ) никогда не разрывается.
    """
    lines = block.split("\n")
    header, rows = lines[:2], lines[2:]
    header_text = "\n".join(header)
    # Части примерно равного размера, чтобы не оставлять «хвост» из одной строки
    n_parts = math.ceil(len(block) / max_chars)
    target = len(header_text) + (len(block) - len(header_text)) / n_parts
    parts, current = [], []
    for row in rows:
        if current and len(header_text) + sum(len(r) + 1 for r in current) + len(row) > target:
            parts.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join(header + current))
    return parts


def _split_block(block: str, max_chars: int) -> list[str]:
    """Блок длиннее лимита: если это таблица (возможно, с заголовком раздела
    сверху), режем по строкам таблицы; иначе оставляем блок целым."""
    lines = block.strip().split("\n")
    start = next((i for i, line in enumerate(lines) if line.lstrip().startswith("|")), None)
    table = lines[start:] if start is not None else []
    if len(table) < 3 or not all(line.lstrip().startswith("|") for line in table):
        return [block]
    prefix = "\n".join(lines[:start])
    parts = _split_table("\n".join(table), max_chars - len(prefix))
    if prefix:
        parts[0] = f"{prefix}\n{parts[0]}"
    return parts


def _split_long(text: str, max_chars: int) -> list[str]:
    """Делит текст по пустым строкам, не разрывая абзацы/списки/строки таблиц."""
    if len(text) <= max_chars:
        return [text]
    blocks: list[str] = []
    for b in re.split(r"\n\s*\n", text):
        if not b.strip():
            continue
        blocks.extend(_split_block(b, max_chars) if len(b) > max_chars else [b])
    parts: list[str] = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if current and len(candidate) > max_chars:
            parts.append(current)
            current = block
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def chunk_document(doc: Document, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    stem = doc.source.rsplit(".", 1)[0]
    chunks: list[Chunk] = []
    sections = _split_sections(doc.text)
    meeting_date = next((line.strip() for line in sections[0].lines
                         if re.match(r"^\*\*Дата встречи:\*\*", line)), "")
    for section in sections:
        if not _has_body(section.lines):
            continue
        body = "\n".join(section.lines).strip()
        for part in _split_long(body, max_chars):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{stem}#{idx:02d}",
                    source=doc.source,
                    heading_path=section.path,
                    text=part.strip(),
                    position=idx,
                    search_metadata=meeting_date if meeting_date not in part else "",
                )
            )
    return chunks


def chunk_documents(docs: list[Document], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    result: list[Chunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, max_chars=max_chars))
    return result
