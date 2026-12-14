#!/usr/bin/env python3
"""Build or update the main-text figure PDFs (`Fig2`–`Fig5`) and check them.

    python3 figures/scripts/make_all.py [name ...] [--out DIR] [-j N]

names: Fig2 Fig3 Fig4 Fig5 (default: all).
  - Fig2, Fig4, Fig5 are generated directly as vector PDFs by Matplotlib (`\\textwidth` wide;
    `Fig5` is `\\columnwidth` wide).
  - Fig1 (`Fig1.pdf`, `fig1c_errors.pdf`, `fig1c_times.pdf`) and Fig3 (`Fig3.pptx`, `Fig3.pdf`)
    are assembled in PowerPoint and kept as hand-edited master copies. For `Fig3`, `make_all.py`
    regenerates the standalone data panels `Fig3b.pdf` and `Fig3c.pdf` (`--panels`) and, if
    `Fig3.pptx` and `Fig3.pdf` exist in `--out` (and `pypdf` is installed), updates the vector
    plots in `Fig3.pptx` and `Fig3.pdf` in place (`--update`) without overwriting panel a.
Each figure script can also be run alone: `python3 figures/scripts/make_fig2_memory.py [outdir]`, ...
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent
SCRIPTS = {
    'Fig2': 'make_fig2_memory.py',
    'Fig3': 'make_fig3_transversal_rb.py',
    'Fig4': 'make_fig4_auto_fold.py',
    'Fig5': 'make_fig5_entangled_states.py',
}
NAMES = list(SCRIPTS)


def run(name, out):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    script = str(HERE / SCRIPTS[name])
    if name == 'Fig3':
        r = subprocess.run([sys.executable, script, '--panels', str(out)], cwd=str(HERE), env=env,
                           capture_output=True, text=True)
        out_lines = (r.stdout + r.stderr).strip().splitlines()
        pptx, pdf = out / 'Fig3.pptx', out / 'Fig3.pdf'
        if r.returncode == 0 and pptx.is_file() and pdf.is_file():
            has_pypdf = subprocess.run([sys.executable, '-c', 'import pypdf'], env=env,
                                       capture_output=True).returncode == 0
            if has_pypdf:
                r2 = subprocess.run([sys.executable, script, '--update', str(pptx), str(pdf)],
                                    cwd=str(HERE), env=env, capture_output=True, text=True)
                out_lines += (r2.stdout + r2.stderr).strip().splitlines()
                if r2.returncode != 0:
                    return name, r2.returncode, out_lines[-4:]
        return name, r.returncode, out_lines[-4:]
    r = subprocess.run([sys.executable, script, str(out)], cwd=str(HERE), env=env,
                       capture_output=True, text=True)
    return name, r.returncode, (r.stdout + r.stderr).strip().splitlines()[-4:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', default=NAMES)
    ap.add_argument('--out', default=str(FIGDIR))
    ap.add_argument('-j', type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = [n for n in a.names if n not in NAMES]
    if bad:
        sys.exit(f'unknown figure(s): {bad}; choose from {NAMES}')
    with ThreadPoolExecutor(max_workers=a.j) as ex:
        results = list(ex.map(lambda n: run(n, out), a.names))
    failed = [n for n, code, _ in results if code]
    for n, code, tail in results:
        print(f'{n}: {"ok" if code == 0 else "FAILED"}')
        if code:
            print('   ' + '\n   '.join(tail))
    pdfs = [str(out / f'{n}.pdf') for n, code, _ in results if code == 0 and (out / f'{n}.pdf').is_file()]
    chk = subprocess.run([sys.executable, str(HERE / 'check_pdf.py'), *pdfs]) if pdfs else None
    sys.exit(1 if failed or (chk and chk.returncode) else 0)


if __name__ == '__main__':
    main()
