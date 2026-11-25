from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SOURCE_DIRS = [Path("data/sample_docs"), Path("data/uploads")]


@dataclass
class Table:
    name: str
    source: str
    frame: pd.DataFrame


def load_tables() -> dict[str, Table]:
    tables: dict[str, Table] = {}
    for folder in SOURCE_DIRS:
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            suffix = path.suffix.lower()
            try:
                if suffix == ".csv":
                    frames = {path.stem: pd.read_csv(path)}
                elif suffix == ".xlsx":
                    frames = {
                        f"{path.stem} - {sheet}": frame
                        for sheet, frame in pd.read_excel(path, sheet_name=None).items()
                    }
                else:
                    continue
            except Exception:
                continue
            for name, frame in frames.items():
                tables[name] = Table(name, path.name, frame.dropna(how="all"))
    return tables


def categorical_columns(frame: pd.DataFrame) -> list[str]:
    limit = max(2, len(frame) // 2)
    return [
        column
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
        and frame[column].nunique() <= min(12, limit)
    ]
