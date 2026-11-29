#!/usr/bin/env bash
# Render poster/Capstone_Poster.docx to PDF and a PNG preview (one LibreOffice process, throwaway
# profile). Calibri, the template's font, is not installed on this machine, so LibreOffice renders
# with its fallback (DejaVu Sans, wider than Calibri); the .docx itself keeps Calibri. LibreOffice 7.3
# stores the figures in the PDF at 300 ppi (JPEG); the .docx holds the 400 dpi PNGs.
# Usage, from the study folder:  bash poster/render_poster.sh [WORKDIR]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$(mktemp -d)}"
mkdir -p "$WORK"
nice timeout 300 soffice --headless "-env:UserInstallation=file://$WORK/lo_profile" \
  --convert-to pdf --outdir "$HERE" "$HERE/Capstone_Poster.docx" >/dev/null 2>&1
pdftoppm -r 110 -png -singlefile "$HERE/Capstone_Poster.pdf" "$HERE/Capstone_Poster"
pdfinfo "$HERE/Capstone_Poster.pdf" | grep -E "^(Pages|Page size)"
