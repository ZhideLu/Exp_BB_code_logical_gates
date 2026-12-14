"""Figure style of the analysis scripts of the gate experiments (Exp_transversal, Exp_reference,
Exp_automorphism, Exp_fold, Exp_GHZ_Bell) and inline display of the PDF figures in the notebooks.
"""

import os

ARIAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Arial.ttf")


def plot_style():
    """Matplotlib settings of the analysis figures: Agg backend, Arial (Arial.ttf of this folder)
    at 7 pt, thin axes and ticks, TrueType fonts in the PDF."""
    import matplotlib
    from matplotlib import font_manager

    matplotlib.use("Agg")
    try:
        font_manager.fontManager.addfont(ARIAL)
        matplotlib.rcParams["font.family"] = "Arial"
    except Exception:  # Arial.ttf missing or unreadable: matplotlib's default font
        pass
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 7, "axes.linewidth": 0.5,
                                "xtick.major.width": 0.5, "ytick.major.width": 0.5})


def show_pdf(path, width=700):
    """Show page 1 of a PDF in a notebook, rendered in memory with PyMuPDF or pdf2image (no file is
    written); without either package only the path is printed. Nothing is shown if the file does
    not exist."""
    if not os.path.exists(path):
        return
    png = None
    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        png = pymupdf.open(path)[0].get_pixmap(dpi=150).tobytes("png")
    except Exception:  # package missing or the PDF cannot be rendered
        try:
            import io

            from pdf2image import convert_from_path

            buf = io.BytesIO()
            convert_from_path(path, dpi=150, first_page=1, last_page=1)[0].save(buf, format="PNG")
            png = buf.getvalue()
        except Exception:
            pass
    if png is None:
        print("figure:", path)
    else:
        from IPython.display import Image, display

        display(Image(data=png, width=width))
