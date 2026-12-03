#!/usr/bin/env bash
# Assemble the static site in _site/ (what GitHub Pages serves). PDFs are taken from latex/*.pdf.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir -p _site/pdf
cp -r index.html models css js params _site/
shopt -s nullglob
pdfs=(latex/[0-9][0-9]-*.pdf)
if ((${#pdfs[@]})); then cp "${pdfs[@]}" _site/pdf/; else echo "warning: no PDFs in latex/ (run latexmk there first)"; fi
echo "site assembled in _site/ ($(find _site -type f | wc -l) files)"
