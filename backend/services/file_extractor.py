import fitz
import docx
import openpyxl
import os


class FileExtractor:

    def extract(self, file_path: str) -> str:
        extension = os.path.splitext(file_path)[1].lower()
        extractor_map = {
            ".pdf":  self._extract_pdf,
            ".docx": self._extract_word,
            ".xlsx": self._extract_excel,
            ".txt":  self._extract_txt,
        }
        extractor_fn = extractor_map.get(extension)
        if not extractor_fn:
            raise ValueError(f"Unsupported file Type: {extension}")
        text = extractor_fn(file_path)
        if not text or len(text.strip()) < 10:
            raise ValueError("Could not extract readable text from this file.")
        return text

    def _extract_pdf(self, path: str) -> str:
        text = ""
        with fitz.open(path) as doc:
            for page_number, page in enumerate(doc):
                text += f"\n--- Page {page_number + 1} ---\n"
                text += page.get_text()
        return text

    def _extract_word(self, path: str) -> str:
        doc = docx.Document(path)
        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs)

    def _extract_excel(self, path: str) -> str:
        wb = openpyxl.load_workbook(path, data_only=True)
        all_text = []
        for sheet in wb.worksheets:
            all_text.append(f"\n=== Sheet: {sheet.title} ===")
            for row in sheet.iter_rows(values_only=True):
                row_text = " ".join([
                    str(cell) for cell in row
                    if cell is not None and str(cell).strip()
                ])
                if row_text.strip():
                    all_text.append(row_text)
        return "\n".join(all_text)

    def _extract_txt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
