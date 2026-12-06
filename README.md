# When to Resize Images or Prune Visual Tokens for Low-Latency Document Understanding

Public code, SHA-256-verified evaluation archives, statistical audit pipeline, programmatic TikZ figure generators, and LaTeX manuscript source for:

> **When to Resize Images or Prune Visual Tokens for Low-Latency Document Understanding**  
> Xiaoyu He — Chengdu Neusoft University, Chengdu, Sichuan, China  
> Email: `hexiaoyu@nsu.edu.cn` · ORCID: [0009-0005-0467-658X](https://orcid.org/0009-0005-0467-658X)  
> Manuscript prepared for submission to *Neurocomputing* (Elsevier, traditional subscription route).

---

## Overview & Headline Findings

Dynamic-resolution vision-language models (VLMs) face a practical training-free first-token compression choice: resampling the image via native scaling (continuous grid resizing or multi-tile reduction) or dropping visual tokens before, inside, or after the vision encoder. This replication archive consolidates five completed runs totaling **73,708 scheduled VLM evaluation cells** (`69,952` live attempts, `3,756` shared observations, `73,694` scored, `14` full-resolution OOMs, `0` unexpected errors), **360 synthetic decoder-prefill Roofline timings** across three GPUs (`0` OOM), and **384 selector-only device calls** (`192` image–threshold pairs).

| Finding | Scope | Verified Result |
|---|---|---|
| Cross-GPU Roofline crossings (`Qwen3-VL-4B`, FP16, `B=1/2/4`) | T4 / L4 / V100-SXM2 | `K_cross = 96/64/64` (T4, `K256/K32 = 2.53×`), `160/128/64` (L4), `352/224/96` (V100-SXM2, `K256/K32 = 1.03×`, inverting its 139 FLOP/B datasheet ridge) |
| Five-point `Qwen3-VL-8B` floor sweep (`panel_160`, single session) | 22 arms, `3,520` cells | `1,280/1,280` exact parity with `shield-01`; at 25%, `F=64–96` is sub-ms (`+2.50/+3.12 pp` resize, `+6.25/+9.53 pp` PixelPrune) vs. paid jump at `F=128→256` (`+14.27/+18.45 ms`) |
| Official 1,000-prompt OCRBench floor mechanism | 930 image clusters | Floored PixelPrune 50%: `785 → 830` (`+4.50 pp`, `−4.76 ms`, cluster Holm `p = 0.00080`, McNemar Holm `p = 4.89×10⁻⁸`); **43 of 45** net gains come from small-page bypass (`N ≤ 256`) |
| Matched-$K$ budget tightening (`50% → 25%`) | `panel_160`, 3 models | All 6 pruning-minus-scaling score gaps shift toward scaling (ClearExit `−8.38/−9.69/−5.52 pp`, Holm `p > 0.05` across 75 contrasts; InternVL3-8B PreViT-Grad Holm `p = 0.0256`) |
| Memory completion under 24 GB ceiling | `Qwen3-VL-8B`, `panel_160` | Full resolution hits `9/160` OOMs (`0.855` unconditional score); every compressed arm completes `160/160` (`25%` floored resize: `0.896`, `18,118 MiB`) |
| High-resolution tail (`N > 4096`, DocVQA) | 70 scans @ 50% (+48 anchor) | PixelPrune 50% cuts p95 `5.31 → 3.43 s` (Holm `p = 0.0336`, `0` restored groups); cross-budget 25% resize on the 48-page panel hits `2.27 s` p95 (`0.937` score) |
| Official PixelPrune selector replay (`τ = 0.2969`) | L4 / T4 / V100-SXM2 | `32/32` bit-identical masks across all three GPUs; GPU loop slowdown `2.63×` (L4), `2.69×` (T4), `2.72×` (V100) due to host-synchronizing Python iterations |
| Representation & routing diagnostics | 24-page probe / 12-cell / 9 pairs | Qwen4 L5 `group-mean-first` polarity inversion (`0.044` vs. `0.892` AUROC); InternVL3 fixed-depth `+cached_L5` `−0.33 pp` (`[−5.32, +4.76]`, `+12.18 ms`); frozen geometry switch slower in `9/9` pairs (Holm `p = 0.0072`) |

---

## Repository Layout

```text
.
├── exp_v2/                     # Evaluation harnesses, adapters, scorers, deterministic aggregators, checker & unit tests
│   ├── build_paper_stats.py    # Aggregates night-01, addon-01, litmus-01, shield-01 -> master_paper_tables.{json,md}
│   ├── compute_rebuttal_offline.py  # Paired counterfactuals, OCRBench bypass, floor census, TextVQA 10-fold LOO, power
│   ├── build_rebuttal_summary.py    # Merges L4/T4/V100 Roofline, selector replays, 8B floor sweep & 5-run provenance
│   ├── check_tex_numbers.py    # Automated checker verifying 2,100 table values + 700 prose values against JSON archives
│   ├── rebuttal_suite.py       # Cross-GPU Roofline, selector replay, and single-session Qwen3-VL-8B floor suite
│   ├── shield_*.py             # Confirmation outer E2E suite, panels, methods, diagnostics, report
│   ├── litmus_suite.py         # Discovery/litmus calibration suite
│   ├── run_overnight_suite.py  # Multi-stage overnight runner
│   ├── shield_glyph_masks.zip  # 24 SHA-256-matched synthetic glyph masks (seeds 0–23)
│   ├── test_*.py               # Offline unit tests (adapters, suite, litmus, shield, rebuttal)
│   └── requirements.txt        # Python dependencies for GPU execution
├── manuscript/
│   ├── main.tex                # Elsarticle (3p, 11pt) manuscript source
│   ├── main.bbl                # Pre-built BibTeX bibliography (elsarticle-num)
│   ├── main.pdf                # Compiled 31-page manuscript (21p body + 4p refs + 6p Appendices A–C)
│   ├── references.bib          # 42 BibTeX references (all 42 cited)
│   ├── highlights.txt          # 5 Neurocomputing highlights (81, 81, 78, 78, 81 chars incl. spaces)
│   ├── build_figures.py        # Pure-TikZ vector figure generator from verified JSON summaries
│   └── figures/fig1..fig7.tex  # 7 standalone TikZ figure sources
├── results/overnight/
│   ├── master_paper_tables.{json,md}      # Authoritative 4-run summary (SHA-256: acf134aa...)
│   ├── rebuttal_offline_stats.{json,md}   # Authoritative offline audit (SHA-256: 0d415c4b...)
│   ├── rebuttal_master_summary.{json,md}  # Authoritative 5-run merged summary (SHA-256: 484743b7...)
│   └── clearexit-v2-{night,addon,litmus,shield,rebuttal}-01/  # 1,133 public archive files (1,087 SHA-256 payloads)
├── scripts/                    # Parameterized GCP launcher & cross-GPU sweep shell scripts
├── LICENSE                     # MIT License + upstream dependency & dataset notices
└── README.md
```

### Archive Sanitization Note (1,133 Public vs. 1,143 Local Files)

To avoid publishing private cloud-infrastructure identifiers or local workstation paths, **10 unhashed non-payload files** from the 1,143-file local archive (Table 2 in `manuscript/main.tex`) are omitted here:
- 6 raw worker console logs: `clearexit-v2-{night,addon,litmus,shield}-01/*.log`, `clearexit-v2-rebuttal-01/{t4,v100}/run.log`.
- 4 intermediate legacy local-path reports under `clearexit-v2-night-01/`: `analysis_clean.{json,md}`, `stats_audit.{json,md}`.

All **1,087 SHA-256-verified raw payload files** (`1,056` master-verified inputs + `31` `rebuttal-01` checksum-manifest payloads), all `956` prediction shards, all `4` `checksums.sha256` manifests, and all `73,708` VLM cells / `360` Roofline points / `384` selector calls are preserved **verbatim**. Four minor portability normalizations were applied for public release:
1. `exp_v2/compute_rebuttal_offline.py` (line 1011) and `results/overnight/rebuttal_offline_stats.md` (line 765): replaced an absolute virtual-environment path in the reproduction command snippet with `python3` (hence re-hashing `compute_rebuttal_offline.py` yields a different `audit_script_sha256` than recorded in the archived pre-sanitization `rebuttal_offline_stats.json`, while every statistical output is identical).
2. `manuscript/build_figures.py` (line 28): resolves `pdflatex` via `$PDFLATEX` / `shutil.which("pdflatex")` instead of a local macOS TeX path.
3. `exp_v2/check_tex_numbers.py` (line 341): falls back to `manuscript/highlights.txt` when the internal submission-package document is absent.
4. `scripts/*.sh`: parameterized private GCP project, GCS bucket, SSH username, and local Python variables via environment variables (`GCP_PROJECT`, `GCS_BUCKET`, `GCP_USER`, `LOCAL_PYTHON`).

No benchmark images or pretrained model weights are redistributed in this repository.

---

## Pinned Checkpoints & External Dependency

Confirmation and rebuttal runs pin the following HuggingFace revisions (`transformers==5.26.0`, `seed=42`):
- `Qwen/Qwen3-VL-4B-Instruct` — commit `ebb281ec`
- `OpenGVLab/InternVL3-8B-hf` — commit `259a3b64`
- `Qwen/Qwen3-VL-8B-Instruct` — commit `0c351dd0`

All **offline** verification, aggregation, figure generation, and manuscript compilation scripts run **without** GPU dependencies or upstream clones. To re-run live GPU benchmarks involving the official anchored PixelPrune selector (`pred_2d.py`), clone upstream PixelPrune (Apache License 2.0) separately:

```bash
mkdir -p third_party
git clone https://github.com/OPPO-Mente-Lab/PixelPrune.git third_party/PixelPrune
git -C third_party/PixelPrune checkout 8d347eb1bdec92c5991057e75d424ecc1ecfe53e
```

---

## Quick Offline Verification (CPU Only)

Requires Python 3.10+ (standard library only for checksums, `build_figures.py`, and `check_tex_numbers.py`).

### 1. Verify `rebuttal-01` SHA-256 Checksum Manifests

```bash
for d in r1_l4_roofline r1_qwen8_floor t4 v100; do
  (cd "results/overnight/clearexit-v2-rebuttal-01/$d" && shasum -a 256 -c checksums.sha256)
done
```

### 2. Verify All 2,800 Manuscript Numbers & Citations (`0 mismatches`)

```bash
python3 exp_v2/check_tex_numbers.py
```

Checks TeX structure, abstract word count (`240`), `42/42` BibTeX citations, `5` Highlights (`≤85` chars each), `2,100` annotated table values, and `700` contextual prose/deployment numbers directly against the archived JSON tables.

### 3. Regenerate All 7 Pure-TikZ Figures

```bash
python3 manuscript/build_figures.py
```

### 4. Recompile the Manuscript PDF (Optional, requires TeX Live / `elsarticle`)

```bash
cd manuscript
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### 5. Recompute Authoritative Statistics From Raw Shards

```bash
# Re-aggregate the first four runs into master_paper_tables.{json,md}
python3 exp_v2/build_paper_stats.py

# Recompute offline counterfactuals, bypass controls, power & 10-fold TextVQA LOO
python3 exp_v2/compute_rebuttal_offline.py

# Merge L4/T4/V100 Roofline, selector replays & 8B floor sweep
# (Note: writes to results/overnight/rebuttal_master_summary.{json,md} and reports
#  archive_files=1133 on this sanitized public archive vs. 1143 locally;
#  restore with `git checkout -- results/overnight/` to keep the pinned summary.)
python3 exp_v2/build_rebuttal_summary.py
```

---

## Citation

If you find this code, evaluation archive, or diagnostic methodology useful, please cite:

```bibtex
@misc{he2026resizevsprune,
  author       = {Xiaoyu He},
  title        = {When to Resize Images or Prune Visual Tokens for Low-Latency Document Understanding},
  year         = {2026},
  howpublished = {Replication repository, \url{https://github.com/hxttty/vlm-doc-resize-vs-prune}},
  note         = {Manuscript prepared for submission to Neurocomputing}
}
```

## License

Original code, scripts, and generated data summaries are released under the [MIT License](LICENSE). Third-party software (`OPPO-Mente-Lab/PixelPrune`, Apache-2.0), public benchmarks, and model weights remain under their respective upstream licenses.
