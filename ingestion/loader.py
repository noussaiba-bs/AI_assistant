import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

CIRCULAR_ID_RE = re.compile(r"(\d{4}-\d+)")
OBJET_RE = re.compile(r"Objet\s*:\s*(.+)")


def _extract_objet(text: str) -> str | None:
    match = OBJET_RE.search(text)
    if not match:
        return None
    # Objet lines can wrap onto the next line in the source PDF; keep it to one line and trim trailing whitespace.
    return match.group(1).strip().split("\n")[0].strip()


def load_department_pdfs(dataset_root: str, folder: str, department_code: str) -> list[Document]:
    dept_dir = Path(dataset_root) / folder
    if not dept_dir.exists():
        raise FileNotFoundError(f"Department folder not found: {dept_dir}")

    documents: list[Document] = []
    for pdf_path in sorted(dept_dir.glob("*.pdf")):
        pages = PyPDFLoader(str(pdf_path)).load()
        circular_match = CIRCULAR_ID_RE.search(pdf_path.stem)
        circular_id = circular_match.group(1) if circular_match else pdf_path.stem
        objet = _extract_objet(pages[0].page_content) if pages else None

        for page in pages:
            page.metadata.update(
                {
                    "department": department_code,
                    "source_file": pdf_path.name,
                    "circular_id": circular_id,
                    "objet": objet or "",
                }
            )
            documents.append(page)

    return documents
