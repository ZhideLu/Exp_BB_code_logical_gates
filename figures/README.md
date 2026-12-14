# Main-text figures

Scripts (`scripts/`) and generated PDFs for the main-text figures (`Fig1`–`Fig5`). `Fig1` and `Fig3` are assembled in PowerPoint (`.pptx`), while `Fig2`, `Fig4`, and `Fig5` are generated directly with Matplotlib.

| Figure | Script | Data |
|---|---|---|
| `Fig1.pdf`, `fig1c_errors.pdf`, `fig1c_times.pdf` | `scripts/fig1_b_calibration.py` (`fig1_c_gates.py`, `fig1_d_wires.py` for slide helpers) | `Experiment_params/gate_readout_error.xlsx` |
| `Fig2.pdf` | `scripts/make_fig2_memory.py` | `Exp_memory/`, `Exp_memory/Pauli_simulation/`, `Exp_memory/Error_budget/` |
| `Fig3.pdf`, `Fig3b.pdf`, `Fig3c.pdf` | `scripts/make_fig3_transversal_rb.py` | `Exp_transversal/decoding_results/` |
| `Fig4.pdf` | `scripts/make_fig4_auto_fold.py` | `Exp_reference/`, `Exp_automorphism/`, `Exp_fold/` |
| `Fig5.pdf` | `scripts/make_fig5_entangled_states.py` | `Exp_GHZ_Bell/decoding_results/` |

## Run

```bash
python3 figures/scripts/make_all.py                   # generate/update Fig2–Fig5 and run checks
python3 figures/scripts/make_fig2_memory.py [outdir]  # generate a single figure
python3 figures/scripts/check_pdf.py figures/*.pdf    # check widths, fonts, text sizes, and margins
```

Pure-Matplotlib figures (`Fig2`, `Fig4`, `Fig5`, and `make_fig3_transversal_rb.py --panels`) require `matplotlib`, `numpy`, `scipy`, `stim`, and `fonttools` (plus `openpyxl` for `fig1_b_calibration.py`, `pypdf` for restamping `Fig3.pdf`, and `pdfplumber` + `Pillow` for full glyph-size checks in `check_pdf.py`). Rebuilding `.pptx` slides from scratch additionally requires `python-pptx`, `lxml`, LibreOffice, and Arial / Arial Unicode MS fonts (`ARIAL_DIR`).
