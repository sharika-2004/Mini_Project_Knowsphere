import re
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.ingestion.loaders import file_hash, load_file


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int
    section: str
    kind: str
    doc_hash: str

    @property
    def embed_text(self) -> str:
        return f"{self.source} | {self.section}\n{self.text}"

    def metadata(self) -> dict:
        return {
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "kind": self.kind,
            "doc_hash": self.doc_hash,
        }


def _units(text: str, size: int) -> list[str]:
    units = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= size:
            units.append(line)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            for start in range(0, len(sentence), size):
                units.append(sentence[start:start + size])
    return units


def _tail(units: list[str], overlap: int) -> tuple[list[str], int]:
    kept: list[str] = []
    total = 0
    for unit in reversed(units):
        if total + len(unit) + 1 > overlap:
            break
        kept.insert(0, unit)
        total += len(unit) + 1
    return kept, total


def split_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    current: list[str] = []
    length = 0
    for unit in _units(text, size):
        if current and length + len(unit) + 1 > size:
            chunks.append("\n".join(current))
            current, length = _tail(current, overlap)
        current.append(unit)
        length += len(unit) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_document(path) -> list[Chunk]:
    path = Path(path)
    doc_hash = file_hash(path)
    chunks: list[Chunk] = []
    for section in load_file(path):
        for body in split_text(section.text, settings.chunk_size, settings.chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_hash[:10]}-{len(chunks)}",
                    text=body,
                    source=section.source,
                    page=section.page,
                    section=section.section,
                    kind=section.kind,
                    doc_hash=doc_hash,
                )
            )
    return chunks
