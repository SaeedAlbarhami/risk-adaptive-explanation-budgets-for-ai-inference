#!/usr/bin/env bash
# Export the RAEBA project notebook to clean HTML and PDF.
#   1. Runs `jupyter nbconvert --to html --no-input` to strip code cells.
#   2. Renders the resulting HTML to PDF via headless Chrome.
# Usage:   ./export_report.sh
set -euo pipefail

# -------- Config --------
NOTEBOOK="CENG709_SP26_PRJ_G08_FinalProject.ipynb"
HTML_OUT="CENG709_SP26_PRJ_G08_FinalProject.html"
PDF_OUT="CENG709_SP26_PRJ_G08_FinalProject.pdf"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Always run from the project root (script lives in assets/)
cd "$(dirname "$0")/.."

# -------- Prerequisite checks --------
echo "==> Checking prerequisites"

if ! command -v jupyter >/dev/null 2>&1; then
  echo "ERROR: jupyter not found on PATH. Activate your Python env first."
  exit 1
fi

if [ ! -f "$NOTEBOOK" ]; then
  echo "ERROR: $NOTEBOOK not found in $(pwd)"
  exit 1
fi

if [ ! -x "$CHROME" ]; then
  echo "ERROR: Google Chrome not found at: $CHROME"
  echo "  Install Chrome or edit the CHROME path in this script."
  exit 1
fi

echo "    jupyter: $(jupyter --version | head -1)"
echo "    chrome:  $CHROME"
echo "    input:   $NOTEBOOK"

# -------- Step 1: notebook -> HTML (code hidden) --------
echo ""
echo "==> Step 1/2  Exporting notebook to clean HTML (no code cells)"
jupyter nbconvert --to html --no-input "$NOTEBOOK"

if [ ! -f "$HTML_OUT" ]; then
  echo "ERROR: expected $HTML_OUT was not produced."
  exit 1
fi

HTML_SIZE=$(stat -f%z "$HTML_OUT" 2>/dev/null || stat -c%s "$HTML_OUT")
echo "    HTML size: $(( HTML_SIZE / 1024 )) KB"

# -------- Step 2: HTML -> PDF via headless Chrome --------
echo ""
echo "==> Step 2/2  Rendering HTML to PDF via headless Chrome"
rm -f "$PDF_OUT"

"$CHROME" \
  --headless \
  --disable-gpu \
  --no-sandbox \
  --no-pdf-header-footer \
  --print-to-pdf-no-header \
  --print-to-pdf="$(pwd)/$PDF_OUT" \
  "file://$(pwd)/$HTML_OUT"

if [ ! -f "$PDF_OUT" ]; then
  echo "ERROR: expected $PDF_OUT was not produced."
  exit 1
fi

PDF_SIZE=$(stat -f%z "$PDF_OUT" 2>/dev/null || stat -c%s "$PDF_OUT")
echo "    PDF size:  $(( PDF_SIZE / 1024 )) KB"

# Quick validity check on the PDF
HEADER=$(head -c 5 "$PDF_OUT")
if [ "$HEADER" != "%PDF-" ]; then
  echo "ERROR: $PDF_OUT does not start with %PDF- header. Something went wrong."
  exit 1
fi

# -------- Done --------
echo ""
echo "==> Done"
echo "    $(pwd)/$HTML_OUT"
echo "    $(pwd)/$PDF_OUT"
