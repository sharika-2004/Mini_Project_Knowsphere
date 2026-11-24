import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from docx import Document
from docx.table import Table
from pypdf import PdfReader

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx"}
ROWS_PER_SECTION = 10


@dataclass
class Section:
    text: str
    source: str
    page: int
    section: str
    kind: str


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_file(path) -> list[Section]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix}")
    loaders = {
        ".pdf": _load_pdf,
        ".docx": _load_docx,
        ".txt": _load_text,
        ".md": _load_text,
        ".csv": _load_csv,
        ".xlsx": _load_xlsx,
    }
    return loaders[suffix](path)


def _load_pdf(path: Path) -> list[Section]:
    reader = PdfReader(str(path))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(text, path.name, number, f"Page {number}", "text"))
    return sections


def _table_to_text(table: Table) -> str:
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if len(rows) < 2:
        return "\n".join(" | ".join(row) for row in rows)
    header = rows[0]
    lines = []
    for row in rows[1:]:
        lines.append("; ".join(f"{h}: {v}" for h, v in zip(header, row)))
    return "\n".join(lines)


def _load_docx(path: Path) -> list[Section]:
    document = Document(str(path))
    sections = []
    heading = "Introduction"
    buffer: list[str] = []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section(text, path.name, 0, heading, "text"))
        buffer.clear()

    for item in document.iter_inner_content():
        if isinstance(item, Table):
            buffer.append(_table_to_text(item))
            continue
        text = item.text.strip()
        if not text:
            continue
        style = item.style.name if item.style is not None else ""
        if style.startswith("Heading") or style == "Title":
            flush()
            heading = text
        else:
            buffer.append(text)
    flush()
    return sections


def _looks_like_heading(line: str) -> bool:
    line = line.strip()
    return 0 < len(line) <= 70 and not line.endswith((".", "!", "?", ":", ",", ";"))


def _load_text(path: Path) -> list[Section]:
    text = path.read_text(encoding="utf-8-sig", errors="ignore").strip()
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    sections = []
    heading = path.stem
    buffer: list[str] = []

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            sections.append(Section(body, path.name, 0, heading, "text"))
        buffer.clear()

    for block in blocks:
        lines = block.split("\n")
        first = lines[0].strip()
        if _looks_like_heading(first) and (len(lines) > 1 or len(blocks) > 1):
            flush()
            heading = first.lstrip("# ").strip()
            rest = "\n".join(lines[1:]).strip()
            if rest:
                buffer.append(rest)
        else:
            buffer.append(block)
    flush()
    return sections


def _dataframe_sections(df: pd.DataFrame, table_name: str, source: str) -> list[Section]:
    df = df.dropna(how="all").fillna("")
    if len(df) == 0:
        return [Section(f"Table '{table_name}' is empty.", source, 0, f"{table_name} (schema)", "table")]
    columns = ", ".join(f"{name} ({dtype})" for name, dtype in zip(df.columns, df.dtypes))
    example = "; ".join(f"{c}: {v}" for c, v in df.iloc[0].items())
    summary = (
        f"Table '{table_name}' has {len(df)} rows and these columns: {columns}.\n"
        f"Example row: {example}"
    )
    sections = [Section(summary, source, 0, f"{table_name} (schema)", "table")]
    for start in range(0, len(df), ROWS_PER_SECTION):
        block = df.iloc[start:start + ROWS_PER_SECTION]
        lines = ["; ".join(f"{c}: {v}" for c, v in row.items()) for _, row in block.iterrows()]
        label = f"{table_name} rows {start + 1}-{start + len(block)}"
        sections.append(Section("\n".join(lines), source, 0, label, "table"))
    return sections


def _load_csv(path: Path) -> list[Section]:
    return _dataframe_sections(pd.read_csv(path), path.stem, path.name)


def _load_xlsx(path: Path) -> list[Section]:
    sections = []
    for sheet, df in pd.read_excel(path, sheet_name=None).items():
        sections.extend(_dataframe_sections(df, f"{path.stem} - {sheet}", path.name))
    return sections
