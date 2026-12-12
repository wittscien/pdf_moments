#!/bin/bash
# Build the note: compile aux/note.tex inside aux/ and copy the PDF to note/note.pdf.
#
#   ./build.sh            compile only (figures already in aux/figures/)
#   ./build.sh --figures  first copy every figure cited as figures/<path> from ../figures/<path>,
#                         overwriting the note's copies (run after re-running the analysis)
#
# The note cites only its own copies in aux/figures/, never ../figures directly.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

if [[ $# -eq 1 && "$1" == "--figures" ]]; then
    python3 "$here/collect_figures.py" --update
else
    python3 "$here/collect_figures.py"
fi

cd "$here/aux"
# pgm2016.sty loads CJKutf8, so the note is compiled with pdfLaTeX.
latexmk -pdf -interaction=nonstopmode -halt-on-error note.tex > build.log 2>&1 || {
    tail -40 build.log
    echo "LaTeX failed; see aux/build.log" >&2
    exit 1
}
cp note.pdf "$here/note.pdf"
echo "Wrote $here/note.pdf"
