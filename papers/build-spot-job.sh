#!/usr/bin/env bash
set -euo pipefail

TEXLIVE_YEAR="${TEXLIVE_YEAR:-2026}"
TEXLIVE_DIR="${TEXLIVE_DIR:-/var/tmp/texlive}"
TEXLIVE_SCHEME="${TEXLIVE_SCHEME:-scheme-small}"
TEXLIVE_PKGS="${TEXLIVE_PKGS:-xurl cm-super}"
TEXLIVE_MIRRORS="${TEXLIVE_MIRRORS:-https://mirror.ctan.org/systems/texlive/tlnet https://mirrors.mit.edu/CTAN/systems/texlive/tlnet https://mirrors.rit.edu/CTAN/systems/texlive/tlnet}"
SCRATCH="${PAPER_BUILD_SCRATCH:-/var/tmp}"
CONTROL_OUT=papers/.spot-out/control
CONTROL_DPI="${CONTROL_DPI:-100}"

usage() {
  cat >&2 <<'EOF'
usage: papers/build-spot-job.sh [--control <published-version-dir>]... [--verify <script>]... <version-dir>...

Run from the repository root. Builds each version dir with papers/build.sh, installing TeX Live
into TEXLIVE_DIR first when pdflatex or bibtex is missing, and refusing a TeX Live other than
TEXLIVE_YEAR. Each --control dir is rebuilt in a scratch copy and compared with its committed
main.pdf: the page count and every rendered page must match. The rebuilt copy is kept under
papers/.spot-out/control/. Each --verify script runs after the builds, from its own directory.
See papers/README.md, "Building on the Spot batch fleet".
EOF
  exit "${1:-2}"
}

controls=()
verifiers=()
dirs=()
while [ $# -gt 0 ]; do
  case "$1" in
    --control|--verify)
      [ $# -ge 2 ] || usage
      case "$1" in --control) controls+=("$2") ;; --verify) verifiers+=("$2") ;; esac
      shift 2 ;;
    -h|--help) usage 0 ;;
    -*) usage ;;
    *) dirs+=("$1"); shift ;;
  esac
done
[ "${#dirs[@]}" -gt 0 ] || usage
[ -f papers/build.sh ] || { echo "error: run from the repository root" >&2; exit 2; }
for dir in ${dirs[@]+"${dirs[@]}"} ${controls[@]+"${controls[@]}"}; do
  [ -f "$dir/main.tex" ] || { echo "error: no main.tex in $dir" >&2; exit 2; }
done
for dir in ${controls[@]+"${controls[@]}"}; do
  [ -f "$dir/main.pdf" ] || { echo "error: --control $dir has no committed main.pdf" >&2; exit 2; }
done
for script in ${verifiers[@]+"${verifiers[@]}"}; do
  [ -f "$script" ] || { echo "error: no such verifier: $script" >&2; exit 2; }
done
mkdir -p "$SCRATCH"

as_root() { if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo "$@"; fi; }

ensure_poppler() {
  if command -v pdfinfo >/dev/null 2>&1 && command -v pdftotext >/dev/null 2>&1 \
     && command -v pdftoppm >/dev/null 2>&1; then return 0; fi
  export DEBIAN_FRONTEND=noninteractive
  as_root apt-get -o Acquire::Retries=3 update -qq
  as_root apt-get -o Acquire::Retries=3 install -y -qq --no-install-recommends poppler-utils
}

texlive_from() {
  local mirror="$1" installer="$2" platform profile bin
  platform="$(perl "$installer" -print-platform | tail -n 1)"
  [ -n "$platform" ] || return 1
  profile="$(dirname "$installer")/texlive.profile"
  cat > "$profile" <<EOF
selected_scheme $TEXLIVE_SCHEME
TEXDIR $TEXLIVE_DIR
TEXMFLOCAL $TEXLIVE_DIR/texmf-local
TEXMFSYSVAR $TEXLIVE_DIR/texmf-var
TEXMFSYSCONFIG $TEXLIVE_DIR/texmf-config
binary_$platform 1
instopt_adjustpath 0
instopt_adjustrepo 1
instopt_letter 0
instopt_portable 0
instopt_write18_restricted 1
tlpdbopt_autobackup 0
tlpdbopt_install_docfiles 0
tlpdbopt_install_srcfiles 0
EOF
  perl "$installer" -profile "$profile" -repository "$mirror" || return 1
  bin="$TEXLIVE_DIR/bin/$platform"
  [ -x "$bin/pdflatex" ] && [ -x "$bin/bibtex" ] || return 1
  if [ -n "$TEXLIVE_PKGS" ]; then
    local -a pkgs
    read -r -a pkgs <<< "$TEXLIVE_PKGS"
    "$bin/tlmgr" -repository "$mirror" install "${pkgs[@]}" || return 1
  fi
  export PATH="$bin:$PATH"
}

install_texlive() {
  local mirror work installer
  for mirror in $TEXLIVE_MIRRORS; do
    work="$(mktemp -d "$SCRATCH/texlive-install.XXXXXX")" || return 1
    if curl -fsSL --retry 3 --max-time 600 -o "$work/install-tl-unx.tar.gz" "$mirror/install-tl-unx.tar.gz" \
       && tar -xzf "$work/install-tl-unx.tar.gz" -C "$work"; then
      installer="$(echo "$work"/install-tl-*/install-tl)"
      if [ -f "$installer" ] && texlive_from "$mirror" "$installer"; then
        rm -rf "$work"
        return 0
      fi
    fi
    echo "TeX Live: install from $mirror failed" >&2
    rm -rf "$work" "$TEXLIVE_DIR"
  done
  return 1
}

ensure_tex() {
  if ! command -v pdflatex >/dev/null 2>&1 || ! command -v bibtex >/dev/null 2>&1; then
    install_texlive || { echo "error: no TeX Live could be installed" >&2; exit 1; }
  fi
  local line
  line="$(pdflatex --version | head -n 1)"
  case "$line" in
    *"TeX Live $TEXLIVE_YEAR"*) ;;
    *) echo "error: $line: expected TeX Live $TEXLIVE_YEAR (set TEXLIVE_YEAR to accept another)" >&2; exit 1 ;;
  esac
  echo "TOOLCHAIN $line"
  echo "TOOLCHAIN $(bibtex --version | head -n 1)"
  echo "TOOLCHAIN LaTeX $(latex_version)"
}

latex_version() {
  local ltx
  ltx="$(kpsewhich latex.ltx)" || return 0
  grep -A1 '^\\edef\\fmtversion' "$ltx" | tail -n 1 | tr -d ' {}'
}

pages() { pdfinfo "$1" | awk '/^Pages:/ { print $2 }'; }

build() {
  local dir="$1" built
  rm -f "$dir/main.pdf"
  papers/build.sh "$dir" || return 1
  built="$(pages "$dir/main.pdf")"
  [ -n "$built" ] || { echo "error: no page count for $dir/main.pdf" >&2; return 1; }
  echo "BUILD_OK $dir pages=$built sha256=$(sha256sum "$dir/main.pdf" | cut -d' ' -f1)"
}

verify() {
  local script="$1"
  (cd "$(dirname "$script")" && python3 -I -B "$(basename "$script")") || return 1
  echo "VERIFY_OK $script"
}

raster_differing_pages() {
  local a="$1" b="$2" da db i n
  da="$(mktemp -d "$SCRATCH/raster-a.XXXXXX")" || return 1
  db="$(mktemp -d "$SCRATCH/raster-b.XXXXXX")" || { rm -rf "$da"; return 1; }
  if ! { pdftoppm -gray -r "$CONTROL_DPI" "$a" "$da/p" && pdftoppm -gray -r "$CONTROL_DPI" "$b" "$db/p"; }; then
    rm -rf "$da" "$db"
    return 1
  fi
  local -a fa=("$da"/*) fb=("$db"/*)
  if [ "${#fa[@]}" != "${#fb[@]}" ]; then echo "-1 ${#fa[@]}"; else
    n=0
    for i in "${!fa[@]}"; do cmp -s "${fa[$i]}" "${fb[$i]}" || n=$((n + 1)); done
    echo "$n ${#fa[@]}"
  fi
  rm -rf "$da" "$db"
}

control() {
  local dir="$1" scratch rebuilt kept diff_pages total
  scratch="$(mktemp -d "$SCRATCH/paper-control.XXXXXX")" || return 1
  mkdir -p "$scratch/$(dirname "$dir")"
  cp -a "$dir" "$scratch/$dir"
  rm -f "$scratch/$dir/main.pdf"
  if ! papers/build.sh "$scratch/$dir"; then
    rm -rf "$scratch"
    return 1
  fi
  rebuilt="$scratch/$dir/main.pdf"
  mkdir -p "$CONTROL_OUT"
  kept="$CONTROL_OUT/$(basename "$dir").pdf"
  cp "$rebuilt" "$kept"
  read -r diff_pages total <<< "$(raster_differing_pages "$dir/main.pdf" "$kept")"
  if [ "$(pages "$dir/main.pdf")" = "$(pages "$rebuilt")" ] && [ "$diff_pages" = 0 ]; then
    echo "CONTROL_SAME $dir pages=$total raster=identical text=$(cmp -s <(pdftotext -layout "$dir/main.pdf" -) <(pdftotext -layout "$kept" -) && echo same || echo differs) bbl=$(cmp -s "$dir/main.bbl" "$scratch/$dir/main.bbl" && echo same || echo differs)"
  else
    echo "CONTROL_DIFF $dir pages_committed=$(pages "$dir/main.pdf") pages_rebuilt=$(pages "$rebuilt") rendered_pages_differing=$diff_pages rebuilt=$kept"
    diff <(pdftotext -layout "$dir/main.pdf" -) <(pdftotext -layout "$kept" -) | head -n 40 || true
  fi
  rm -rf "$scratch"
}

ensure_poppler
ensure_tex
for dir in ${controls[@]+"${controls[@]}"}; do control "$dir"; done
for dir in ${dirs[@]+"${dirs[@]}"}; do build "$dir"; done
for script in ${verifiers[@]+"${verifiers[@]}"}; do verify "$script"; done
echo "SPOT_BUILD_OK builds=${#dirs[@]} controls=${#controls[@]} verifies=${#verifiers[@]}"
