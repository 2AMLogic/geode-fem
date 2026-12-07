# papers/

Paper threads written with the Anvil `paper` skill. Each thread lives in
`papers/<thread>/`. Each version is an immutable `<thread>.N/` dir, with critic
siblings next to it (`.review/`, `.audit/`, `.numeric/`, ...). The current and
Zenodo-published versions are listed below. Historical inputs used by the
retained papers and their tools also stay in-tree (see [Archived versions](#archived-versions)).

| Thread | Current and published versions |
|---|---|
| [`conformal-antenna-diffopt`](conformal-antenna-diffopt/BRIEF.md) | [`conformal-antenna-diffopt.14/`](conformal-antenna-diffopt/conformal-antenna-diffopt.14/main.pdf) (v13 text revision, #1231: the dual arithmetic is described as a plain-Rust dual-number type checked against the Burn production kernels, not run inside a tensor stack; built on the Spot batch fleet, 23 pages as `.13`; published Zenodo v1 is [`.13/`](conformal-antenna-diffopt/conformal-antenna-diffopt.13/main.pdf), DOI 10.5281/zenodo.21480892) |
| [`transmon-benchmark`](transmon-benchmark/BRIEF.md) | [`transmon-benchmark.26/`](transmon-benchmark/transmon-benchmark.26/main.tex) (v25 plus one section, #1488: "GEODE and Palace: Measured Performance and the Complement", built from committed data only; `main.pdf` not yet built; the `.25` revision was: v24 text revision, #1231: Figure 4 legend reads p = 1 and p = 2, and its panel (b) title reads "tensor − scalar" instead of "gap"; the numbers are unchanged; built on the Spot batch fleet, 21 pages as `.24`; published Zenodo v1 is [`.24/`](transmon-benchmark/transmon-benchmark.24/main.pdf), DOI 10.5281/zenodo.23580545) |
| [`motor-gradient-optimization`](motor-gradient-optimization/BRIEF.md) | [`motor-gradient-optimization.24/`](motor-gradient-optimization/motor-gradient-optimization.24/main.pdf) (v23 text revision, #1231: the validation-anchor mean no longer uses the symbol of vacuum permeability, SLSQP's BFGS estimate is named among the fitted search models, the abstract's pair count and four-start factor are stated unambiguously, and Figure 4's "budget" label sits inside the first panel; the numbers are unchanged; built on the Spot batch fleet, 43 pages as `.23`; published Zenodo v1 is [`.23/`](motor-gradient-optimization/motor-gradient-optimization.23/main.pdf), DOI 10.5281/zenodo.23580548; raw traces DOI 10.5281/zenodo.23580550) |

## Archived versions

The following historical inputs stay in-tree:

- **Conformal antenna v1–v11 and their critic siblings.** The evidence verifier
  compares these directories with the merge base and reads v9–v11 directly.
- **Transmon v6–v22.** The v9 and v10 evidence verifiers compare the v6–v8
  manuscripts, and v9 also reads the v6 bibliography. The figure checks read v9 and v19. The evidence
  verifier checks the v10–v22 manuscripts and reads the v9 literature search.
  Anvil also uses the v0 literature search when drafting.
- **Motor v6, v17 and v19–v22.** The coarse-physics screen reads v6.
  Published package links resolve to v17 and v22. Anvil runs the motor checks
  in v22, where they compare earlier versions against v19–v21.

The remaining superseded snapshots and critic siblings pruned in #1416
are available at the annotated git tag **`papers-archive-2026-11`**.
To recover one:

```bash
git checkout papers-archive-2026-11 -- papers/<thread>/<thread>.N
# or read a single file without touching the tree:
git show papers-archive-2026-11:papers/transmon-benchmark/transmon-benchmark.3/main.tex
```

Prose in the `BRIEF.md` files and in older docs that mentions a pruned version
refers to this archive.

## Building a paper

The quickest way, from the repo root:

```bash
papers/build.sh papers/conformal-antenna-diffopt/conformal-antenna-diffopt.14
```

The script runs this sequence inside the version dir:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
# repeat pdflatex while main.log says "Label(s) may have changed",
# up to 5 pdflatex passes in total (anvil paper-audit step 4)
```

The script fails on any compile error, on an undefined citation, or if the
labels haven't converged after 5 passes. Full output goes to
`<version-dir>/build.log`, which is gitignored.

latexmk also works from inside the version dir, and it runs bibtex itself:

```bash
cd papers/conformal-antenna-diffopt/conformal-antenna-diffopt.14
latexmk -pdf -interaction=nonstopmode main.tex
```

You need the `-pdf` flag. Without it, latexmk runs `latex` and builds a DVI,
and the PDF figures fail. No `latexmkrc` is needed.

### TEXINPUTS

You don't need TEXINPUTS for the current versions. Each one ships its own
`anvil-paper.cls`, so a plain `pdflatex main.tex` inside the version dir finds
the class. This is the build `anvil paper-audit` runs, and it's also what a
standalone `source.zip` needs.

`build.sh` sets `TEXINPUTS=".:<repo>/papers/_shared:"`. The class copy in the
version dir always wins, because `.` comes first. `papers/_shared/` is only a
fallback.

**Never point TEXINPUTS at another paper's version dir.** For example, the old
`TEXINPUTS=".:../../transmon-benchmark/transmon-benchmark.6:"` workaround is
broken. Every version dir holds a committed `main.bbl`, and kpathsea searches
TEXINPUTS for it. So on the first pass, pdflatex silently reads the other
paper's bibliography in place of yours. latexmk then sees a `main.bbl` that
already exists and never runs bibtex. The result is `??` citations, and it
looks as if "latexmk doesn't trigger bibtex" (#665). `papers/_shared/` must
only ever hold class or style files, and never a `.bbl` or `.aux`.

### What gets committed

- **Commit `main.tex`, `refs.bib`, `main.bbl`, `main.pdf`, `anvil-paper.cls`,
  `figures/`, and the Anvil state files** (`_progress.json`, `changelog.md`).
  You must commit `main.bbl`, because arXiv and Zenodo don't run bibtex.
- **Don't commit** `*.aux`, `*.log`, `*.out`, `*.blg`, `*.fls`,
  `*.fdb_latexmk`, `*.synctex.gz`, or `build.log`. `papers/.gitignore` already
  ignores them.

## Building on the Spot batch fleet

A host without TeX, such as a Loom dispatch worker, cannot run
`papers/build.sh`. `papers/build-spot-job.sh` is the script a `repo-script`
job runs instead (2am
[`infra/aws/repo-script-batch.md`](https://github.com/2AMLogic/2am/blob/main/infra/aws/repo-script-batch.md)).
The job installs TeX Live on its own scratch disk, builds the version dirs
with `papers/build.sh`, and returns the PDFs. Nothing is installed on the
submitting host.

TeX Live 2026 is the release the v1 PDFs were built with (pdfTeX 1.40.29),
and the job refuses another release unless `TEXLIVE_YEAR` says otherwise. It
installs `scheme-small` and two packages beside it. `xurl` is loaded by the
antenna and transmon `main.tex`. `cm-super` supplies the Type 1 TS1 fonts
for the glyphs all three papers set, the footnote mark and the itemize
bullets. Without it those glyphs fall back to bitmap fonts, and the transmon
paper fails under microtype's font expansion.

The script has to travel in the source tarball. Cut the tarball from a
commit with only the directories the job needs, because `git archive` of the
whole tree is about 750 MB before compression:

```bash
git archive --format=tar.gz -o /tmp/papers.tar.gz HEAD -- \
  papers/build.sh papers/build-spot-job.sh papers/_shared \
  papers/<thread>/<thread>.N ...
```

Then submit it, declaring every file to get back. Agents on loom-workers
pass `--wait-for-capacity 600`.

```bash
python3 <2am>/infra/aws/repo-script-submit.py --tarball /tmp/papers.tar.gz \
  --script papers/build-spot-job.sh \
  --shard "--control papers/<thread>/<thread>.N-1 \
           --verify papers/<thread>/<thread>.N/verify.py \
           papers/<thread>/<thread>.N" \
  --output papers/<thread>/<thread>.N/main.pdf \
  --output papers/<thread>/<thread>.N/main.bbl \
  --output papers/<thread>/<thread>.N/build.log \
  --repo 2AMLogic/geode-fem --commit <sha> --issue <n> \
  --requirements '' --timeout 3000 --max-launch-attempts 2 \
  --wait-for-capacity 600 --out /tmp/papers-run
```

The script runs from the repository root, where the job puts it, and prints
one line per step to the job log:

- `TOOLCHAIN`: the pdflatex, bibtex and LaTeX versions. TeX Live goes into a fresh subdirectory of
  `TEXLIVE_DIR` (default `/var/tmp/texlive`) when `pdflatex` or `bibtex` is
  missing, trying the mirrors in `TEXLIVE_MIRRORS` in turn.
- `CONTROL_SAME` or `CONTROL_DIFF` for each `--control <published-dir>`: the
  dir is rebuilt in a scratch copy and compared with its committed
  `main.pdf`. `CONTROL_SAME` means the same page count and every rendered
  RGB page identical (`pdftoppm` at 100 dpi). The line also says whether the
  extracted text and the BibTeX output match, which they need not, because
  the LaTeX kernel's glyph-to-Unicode tables change between releases. A
  control that differs is reported, not failed. The rebuilt copy is kept
  under `papers/.spot-out/control/`, which is ignored.
- `BUILD_OK <dir> pages=<n> sha256=<hash>`: any stale `main.pdf` is deleted,
  then `papers/build.sh` runs. A build that leaves no PDF fails the job.
- `VERIFY_OK <script>` for each `--verify <script>`, run as
  `python3 -I -B` from the script's directory after the builds. In a
  trimmed tarball only verifiers that read their own version dir can run:
  the motor `verify.py` can, and the antenna and transmon
  `verify_evidence.py` read the repository.

The outputs come back under `/tmp/papers-run/s00/files/` at their declared
paths. Copy each `main.pdf` into its version dir, run the verifiers that
need the repository, and commit. `main.bbl` comes back too: the committed
copy is right when the two are byte-identical.

Validation record (2026-12-06, #1231; heavy image `ami-08688417b66e0c74d`, a
Spot `m7i.4xlarge`; job `rs-20261206T074702Z-a4f4f137`). TeX Live 2026 with
cm-super installed in about a minute. The published `.13`, `.23` and `.24`
sources rebuilt to pages that matched the committed PDFs in grayscale at 100 dpi, and
BibTeX reproduced their `main.bbl` byte for byte. The three controls, the
three builds and the full motor `verify.py` all fit in the job's 102 s of
script wall time. The extracted text of the rebuilt v1 pages differs from
the committed ones only in CMEX display glyphs, which the LaTeX kernel has
mapped to Unicode since 2026-06-01.

## anvil-paper.cls: where it lives

- **`papers/_shared/anvil-paper.cls` is the canonical in-repo copy.** Start new
  threads and new versions from it. Anvil's own source is
  `.anvil/skills/paper/templates/anvil-paper.cls`, but `.anvil/` is gitignored
  and install-managed, so a fresh clone doesn't have it.
- **Every version dir also vendors its own copy.** This keeps each version
  self-contained, which is what Anvil expects. `paper-audit` and `paper-review`
  run plain `pdflatex` in `<thread>.N/`, and the Zenodo or arXiv `source.zip`
  is just the version dir. When `paper-revise` creates `<thread>.N+1/`, copy
  `anvil-paper.cls` forward along with `figures/`. For a new thread, copy it
  from `papers/_shared/`.
- **Don't edit the copies in published versions.** They're frozen snapshots.
  `build.sh` prints a note if a version's copy differs from `_shared`.
- **`_shared` is pinned on purpose.** It matches, byte for byte, the copy that
  `transmon-benchmark.1`–`.6` and `conformal-antenna-diffopt.4` were built against (sha256 `04d59909…a565e`, header "Default LaTeX class for
  anvil:pub"). Upstream Anvil has since revised the class: it loads
  `longtable`, `array`, and `calc` before `caption` (anvil#1328). Refreshing
  `_shared` from upstream is a deliberate change, and you should rebuild the
  current versions afterwards.

## Packaging for Zenodo or arXiv

The version dir is the package:

```bash
cd papers/<thread>/<thread>.N
zip -r ../<thread>.N-source.zip main.tex main.bbl refs.bib anvil-paper.cls figures
```

Check the package by unzipping it into an empty dir and running
`pdflatex main.tex` twice there, with no TEXINPUTS set.
