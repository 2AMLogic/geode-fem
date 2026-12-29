# `geode-fem` Nocturnal Adjoint & Oracle Workbench (`site/`)

Static + client-side interactive web instrument served at <https://geode.2amlogic.com/> (Cloudflare Pages project `geode`).

## Build & Local Preview

Requires only Python 3.11+ standard library (`tomllib`, `json`, `csv`, `hashlib`, `math`).

```sh
python3 site/build.py
python3 -m http.server -d site/public 8080
```

`site/build.py` extracts committed benchmark and Zenodo paper records from `benchmarks/` and `papers/`, asserts published invariants (solve counts, geometric-mean speedups, and AWS Palace parity tolerances), renders the OpenGraph card (`og.png`), and writes cache-busted assets (`?v=<sha256>`) into `site/public/`.
