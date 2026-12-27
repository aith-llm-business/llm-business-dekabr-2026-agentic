"""Загрузка Markdown-документов из каталога.

Каждый документ хранится вместе с именем источника (имя файла), чтобы
происхождение любого фрагмента можно было проследить до исходного файла.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


@dataclass(frozen=True)
class Document:
    source: str  # имя файла, например "tasks.md"
    text: str


def load_documents(directory: str | Path = DEFAULT_DOCUMENTS_DIR) -> list[Document]:
    """Находит все *.md в каталоге (без рекурсии), читает их в UTF-8.

    Порядок детерминирован (сортировка по имени файла), чтобы ID фрагментов
    и результаты оценки воспроизводились между запусками.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Каталог с документами не найден: {directory}")

    documents = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        # Единые переводы строк, без BOM
        text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        documents.append(Document(source=path.name, text=text))

    if not documents:
        raise ValueError(f"В каталоге {directory} нет Markdown-файлов")
    return documents
