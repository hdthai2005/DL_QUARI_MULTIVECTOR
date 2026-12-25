# Hanoi Rent Insight — Course Report

This folder contains the English report source and the assets needed to compile it.
The report uses a white cover with the HUST logo, Latin Modern Roman body text,
left-aligned numbered headings, and an automatic table of contents.

## Files

- `main.tex`: report entry point.
- `sections/`: data, EDA, modeling, background and supplementary evaluation text.
- `references.tex`: bibliography.
- `figures/`: all charts and screenshots included in the report.
- `images/hust-logo.png`: HUST logo reused from the supplied reference PDF.
- `main.pdf` and `Hanoi_Rent_Insight_Report.pdf`: identical compiled report copies.
- `.latexmkrc`: selects XeLaTeX for Unicode text and Latin Modern fonts.

## Compile

Use **XeLaTeX**. The document uses `fontspec`; PDFLaTeX is not suitable.
From this folder, run:

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The result is `build/main.pdf`. Latexmk repeats compilation until the contents,
page references and citations are current. If running XeLaTeX manually, compile
again until there are no unresolved-reference or rerun messages.

For a project containing both `report/` and `slides/`, choose `report/main.tex`
as the main document for the report. The source can find its sections and images
when compiled from the report folder or its parent. Choose XeLaTeX in the editor.

All charts are already included. Compiling the report does not require the rental
dataset, a database, Python, network access or the application repository.

## Optional figure scripts

`generate_figures.py` and `eda_figures.py` belong to the original analysis workflow.
Running them requires its analysis data and Python dependencies. They do not run
during LaTeX compilation. `build.ps1` is the original optional PowerShell/Tectonic
build helper; the XeLaTeX command above is sufficient for this standalone package.
