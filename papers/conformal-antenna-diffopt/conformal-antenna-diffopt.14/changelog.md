# Changelog: conformal-antenna-diffopt.13 → .14

Input: geode-fem#1231, the v2 list after the Zenodo v1 release (antenna item, 2026-10-27). `.13` is the published text and is not edited.

- Section 2.2 (shape adjoint): the forward-mode dual arithmetic was described as running "inside a tensor stack \citep{burn}". The derivative is computed on a plain-Rust dual-number type (`crates/geode-core/src/driven/shape.rs`, `Dual`), a twin of the production kernels, not on Burn. The sentence now says so, and names Burn as the production stack that assembles $A(\omega)$ and against which the dual kernels' values are checked. The `\citep{burn}` citation stays (one use); refs.bib is unchanged.
- `verify_evidence.py`: its author-block checks now accept the corresponding-author footnote added in `.13` (they failed on `.13` itself); the one-time v11-to-v12 comparison runs only in the `.12` source.
- No number, claim, title, author, affiliation, figure, table or DOI changed; no computation run.

Built: `main.pdf` (23 pages, as `.13`) comes from `papers/build-spot-job.sh` on the Spot batch fleet, with TeX Live 2026 (pdfTeX 1.40.29, LaTeX 2026-11-01) and cm-super, job `rs-20261206T074702Z-a4f4f137`. In the same job the `.13` sources rebuilt to pages that render identically in grayscale, at 100 dpi, to the committed `.13/main.pdf`, and BibTeX reproduced the committed `main.bbl` byte for byte. A word-level diff of the extracted text against `.13` shows no wording change beyond the items above.
