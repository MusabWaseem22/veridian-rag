from __future__ import annotations

from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def read_file(path: str) -> str:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if file_path.suffix.lower() in {".md", ".markdown", ".txt"}:
        return file_path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file type: {file_path.suffix}")


def split_documents(file_paths: list[str]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[dict] = []
    for path in file_paths:
        text = read_file(path)
        for i, chunk in enumerate(splitter.split_text(text)):
            chunks.append(
                {
                    "chunk_id": f"{Path(path).name}-{i}",
                    "source": path,
                    "content": chunk,
                }
            )
    return chunks
