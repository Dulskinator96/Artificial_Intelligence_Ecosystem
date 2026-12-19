"""Extract the two-page field report without running headers or footers."""
import re
from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent


def extract_text_from_pdf(pdf_path):
    try:
        pages = []
        for page in PdfReader(pdf_path).pages:
            lines = []
            for raw in (page.extract_text() or "").splitlines():
                line = " ".join(raw.split())
                if not line or line.startswith(("CAP320 /", "Source: installation")):
                    continue
                if re.fullmatch(r"[0-9]+ / [0-9]+", line):
                    continue
                if lines and len(lines[-1]) >= 62 and not lines[-1].endswith("."):
                    lines[-1] += " " + line
                else:
                    lines.append(line)
            if lines:
                pages.append("\n\n".join(lines))
        text = "\n\n".join(pages).strip()
        if not text:
            raise ValueError("No readable text found. Check for scanned or blank pages.")
        output = ROOT / "Selected_Document.txt"
        output.write_text(text + "\n", encoding="utf-8")
        print(f"Saved {output.name} ({len(text)} characters)")
        return text
    except Exception as exc:
        raise RuntimeError(f"PDF extraction failed for {pdf_path}: {exc}") from exc


def main():
    pdf_path = "OMEN-case-study.pdf"
    extract_text_from_pdf(ROOT / pdf_path)


if __name__ == "__main__":
    main()
