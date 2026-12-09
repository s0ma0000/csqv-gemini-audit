**English** | [日本語](README.ja.md)

Detailed documents in docs/ are in Japanese; this README is the English summary.

# Preregistered, Independently Verified Study of Variable-Radius Circle Packing (`csqv`)

![Animation created by Gemini (Neon)](outputs/figures/hero_3step_en.gif)

Animation created by Gemini (Neon)

This repository contains the code, preregistration document, aggregated outputs, and figures for a case study on maximizing the sum of radii $\sum_{i=1}^N r_i$ of $N$ non-overlapping variable-radius circles inside the unit square $[-0.5, 0.5]^2$ (Packomania category `csqv`). It examines how reliable LLM-assisted optimization results can be made through preregistration, code freezing, and independent verification.

> **Status and Coordinates**
> - These 26 configurations were submitted to Packomania on 2026-12-05 and are pending review. They are *candidates* that exceed the best publicly available values at submission time (the Packomania table dated 2026-11-17 and Audrey Hillenbrand's results published 2026-12-01). Earlier submissions covering the same N are also pending, so we do not call them new records until they appear in the table.
> - Coordinates are withheld until the review is complete. SHA-256 hashes of the submitted files are listed in `SUBMISSION_26_HASHES.md`, so the files can be checked against them once released. Third-party coordinate data (`data/`) are also excluded from this repository.

---

## 1. Summary of What We Did

1. **Strict Audit of the Official Table (G0–G1)**: We audited the Packomania `csqv` table (dated `2026-11-17`, all 5,112 rows) and recorded 127 consecutive non-monotonic rows, discrepancies between the HTML sums and the exact sums of the 12-digit coordinate files (4,599 rows; up to `8.7e-11`), and an unshrunk zero-tolerance pass rate of `0.137%` in 12-digit fixed-point format (`0%` for $N > 100$) (`outputs/g0_summary.json`). These discrepancies (up to 8.7×10⁻¹¹) come from rounding coordinates to 12 digits; they are not errors in the records. We examined them to choose the precision of our own submission files.
2. **Preregistered Holdout Comparison (G3)**: We locked the decision criterion, target rows, and execution order in advance (`docs/preregistration.md`), developed 8 variants solely on 8 `dev` rows, and froze the best-performing variant (`Arm1`: `v6_mech_slp_rescue`). In a single holdout comparison against the fixed baseline `Arm0′` on 15 unseen `eval` rows (60 seconds per row, alternating order), `Arm1` achieved 12/15 wins (one-sided sign test, p = 576/32768 ≈ 0.018), exactly at the preregistered threshold; with other seeds (post hoc) the count ranged from 10 to 12. (`outputs/g3_eval_15rows_results.json`, `outputs/exp2_eval_multiseed_results.json`). A post-hoc ablation attributed **81.2%** of the mean gain to convergence stabilization (CCP-SLP rescue) and **18.8%** to local-escape moves (`outputs/exp1_eval_ablation_arm0p_slp.json`).
3. **Preregistered Hypothesis Test (G5 Round 2)**: We tested the hypothesis that targeting rows with large negative residuals below a smooth curve increases the hit rate, comparing **45 targeted rows vs 45 random rows** from untried $N \in [501, 1500]$ (60 seconds per row, alternating order). Under the preregistered decision rule, the hypothesis was not supported: 0/45 hits for targeted rows vs 2/45 for random rows (Fisher's exact test, two-sided p = 0.49). (`outputs/g5_round2_comparison.json`; exact two-sided $p = 0.4944$). The last 2 candidates (`N = 567, 856`) came from this random group.
4. **Dual Exact Verification and Independent Verification of 26 Candidates**: For all 26 candidates ($N = 567$ to $1397$), we truncated 50-digit shrunk artifacts `(a′)` to 30-digit `.pck` files and verified exact agreement between two implementations (rational `fractions.Fraction` and 80-digit `mpmath`), unshrunk zero overlap, and that pairs with a gap below 3×10⁻¹² are counted as contacts, and their number is at least 3N. An independent verifier written and run on the Claude side checked 135 files with **0** numerical discrepancies (all 26 submitted rows verified) before submission (`SUBMISSION_26_HASHES.md`, `outputs/g5_indep_verify_manifest.json`). All 26 candidates start from configurations published in the Packomania table (version of 2026-11-17): 19 by Jean-René Denoual and 7 by Audrey Hillenbrand. In 18 cases we started from the configuration for the same N; in 8 cases we inserted one circle into the configuration for N−1. We thank them for publishing their configurations.
5. **Public Error Log**: While verifiers protected numerical correctness, mistakes still occurred in prose, implementation, procedure, citation checks, and supervision. We log all eight errors found during the project: six by Gemini, one shared by Gemini and the supervisors, and one by the supervisors (the human and the advising AI). See `docs/related_work.md` Section 3.3.

---

## 2. Repository Structure

| Path | Contents |
|---|---|
| `src/` | Exact verifiers (`verifier_fractions.py`, `verifier_mpmath.py`), optimization solvers, audit/experiment/plotting scripts |
| `tests/` | Unit tests for verifiers, solvers, audit logic, and plot feasibility gate (no external data required; 22 tests) |
| `docs/preregistration.md` | Preregistration document in Japanese (Sections 1–10: primary criteria, addenda, submission status) |
| `docs/related_work.md` | Related work review in Japanese (including Sander `arXiv:2609.05093v1` PDF comparison table and all 8 logged errors) |
| `outputs/*.json` | Aggregated JSON results for audits, holdout comparisons, ablation, multi-seed runs, Round 2, 26-row checks, and figure manifests (no full packing coordinates) |
| `outputs/figures/` | Figures ①–④ (detailed `gc_01`–`gc_04`, minimal `sns_01`–`sns_04`, and synthetic toy animations `hero_3step_en.gif`, `hero_toy_demo.gif`) |
| `SUBMISSION_26_HASHES.md` | Filenames, SHA-256 hashes, sums of radii, and contact counts for the 26 submitted files (no coordinates) |
| `EXTERNAL_DATA.md` | Download instructions and SHA-256 checksums for external datasets (Packomania and Hillenbrand public CSV) |
| `README.ja.md` | Japanese README |
| `LICENSE` | Dual license (code: MIT / documentation, figures, aggregated data: CC BY 4.0) |
| `.python-version` | Pinned Python version (`3.13`) |

---

## 3. Reproduction

### 3.1 Environment Setup (`uv` recommended, Python 3.13)

`.python-version` specifies Python `3.13`.

```bash
uv sync
```

### 3.2 Tests and Figure Regeneration Without External Data

Unit tests and regeneration of Figures ①–④ (both detailed and minimal editions) and the toy hero GIFs run without `data/`:

```bash
# Unit tests (verifiers, solvers, audit logic, and plot gate; 22 tests)
uv run --python 3.13 pytest -q

# Regenerate Figures ①–④ (detailed edition: toy GIF + 4 PNGs)
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_gemini_challenge_visuals

# Regenerate Figures ①–④ (minimal edition: toy GIF + 4 PNGs)
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_sns_visuals

# Regenerate hero animation GIFs (hero_3step_en.gif / hero_toy_demo.gif)
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_hero_3step_gif
uv run --python 3.13 --with matplotlib --with pillow python -m src.generate_hero_gif
```

### 3.3 Full Pipeline Requiring External Data (G0 Audit, Search, $R(N)$ Analysis)

- **25 scripts** in `src/` require external data under `data/` (`g0_audit_csqv.py`, `g1_calibrate.py`, `stage_c_rn_refined.py`, `g2_*`, `g3_*`, `g5_*`, and other search, diagnostic, and submission scripts). See **`EXTERNAL_DATA.md`** for source URLs, local paths, and SHA-256 verification commands.
- **Scope of reproducibility**: We have not verified whether re-running the search using only public data reproduces the exact same packing configurations (time-budgeted search, hardware differences, random seeds, and floating-point variations can lead to different local solutions).

---

## 4. Public-Release Redactions and External Reference Values

### 4.1 Files Partially Redacted for the Public Release

To avoid publishing coordinates or direct email addresses, two files were redacted in this public release. **The hash ledger (`outputs/g2_hashes.json` and the private experiment log ledger) records the original hashes.**

| File | Original SHA-256 (Ledger Value) | Public-Release SHA-256 | Public-Release Edit |
|---|---|---|---|
| `outputs/g2_summary.json` | `e60373d4ad4b8c3681e9fe2ca43f862b87b1023978199389a7edce961de97d64` | `f15f0d4ae085f8b86694586da1c08bd8aa1f7b1a021b21070422080524335f90` | Removed `inserted_circle_50d` and `inserted_circle_12d` (`x, y, r`) for the 3 G2 pilot rows (`N = 501, 546, 603`); all aggregated sums and metrics are preserved |
| `src/g5_rebuild_submission.py` | `7ac1964bebd3caf0decb84cbb069441b9a130efef10b4d3cbd501e9a1e8e24a5` | `41068de4a8fe00c4788199b2ac5a3b7176276f80aaecb9cca6fae956e3a770ee` | Replaced 2 recipient email addresses on lines 299–300 of the email-draft template with `<PACKOMANIA_MAINTAINER_EMAIL>` |

### 4.2 External Reference Values Included for Comparison

For comparison and verification, `outputs/*.json` includes a subset of **sums of radii for 254 values of $N$** from the following public sources with attribution (no third-party coordinate data are included):

- **Packomania `csqv` table** (maintained by Eckard Specht, dated `2026-11-17`): https://www.packomania.com/csqv/csqv.html
- **Audrey Hillenbrand's public summary table** (`2026-12-01`, `Audrey-makes/Circles-in-a-Square`, commit `81b80a11fa14f7d79f42d6b933c5b018fcfdec1b`): https://github.com/Audrey-makes/Circles-in-a-Square

---

## 5. Gemini Challenge Note

This is a personal project and does not represent the views of Google. It was carried out as part of the Google AI Student Ambassador program.
- Official blog: https://sites.google.com/qutori.jp/gemini-student-community/

---

## 6. License

- **Source code** (`src/`, `tests/`, `pyproject.toml`, `uv.lock`, `.python-version`): **MIT License**
- **Documentation, figures, and aggregated outputs** (`docs/`, `outputs/`, `README.md`, `README.ja.md`, `SUBMISSION_26_HASHES.md`, `EXTERNAL_DATA.md`): **CC BY 4.0**

See [LICENSE](LICENSE) for full details.
