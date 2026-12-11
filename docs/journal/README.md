# Journal manuscript (IRO Journals format)

- `Journal_Paper_IRO.docx` – manuscript on the official IRO template package (header, styles, numbering, A4 margins kept). Equations are native Word equations.
- `Journal_Paper_IRO.pdf` – print version (87 pages). Built from the same text; equations are placed as images because the build container has no LibreOffice Math.
- Rebuild: `python scripts/make_journal.py TEMPLATE.docx docs/journal/Journal_Paper_IRO.docx [--eq-images]`, then `soffice --headless --convert-to pdf`.
- All text, numbers, tables and figures come from `thesis/content.json`; the script only re-orders, renumbers and re-formats.
- To fill in by the authors: author names, affiliations, e-mails, biographies and photographs (placeholders in square brackets), and the 24 `[CITATION NEEDED]` markers (see `thesis/OPEN_ITEMS.md`).
