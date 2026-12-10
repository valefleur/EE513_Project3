"""Tests for my_library/latex_formatter.py (escape, latex_pm, generate_table options).

Run with:  uv run pytest tests -q
The pdflatex tests are skipped when pdflatex is not installed.
"""
import shutil
import subprocess

import textwrap
import pytest

import my_library.latex_formatter as lf

LETTER_PREAMBLE = ("\\documentclass[letterpaper,11pt]{article}\n\\usepackage[margin=1in]{geometry}\n"
                   "\\usepackage{graphicx}\n\\begin{document}\n")
needs_latex = pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")


def _compile(tmp_path, tex):
    """Compile `tex` inside a US-letter, 1-inch-margin document; return (process, log text)."""
    (tmp_path / "t.tex").write_text(LETTER_PREAMBLE + tex + "\n\\end{document}\n")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    return r, (tmp_path / "t.log").read_text(errors="replace")


def test_escape_covers_every_special_character():
    assert lf.latex_escape("50% of a_b & c#1 $x$ {y} ~z ^w") == \
        r"50\% of a\_b \& c\#1 \$x\$ \{y\} \textasciitilde{}z \textasciicircum{}w"
    assert lf.latex_escape("a\\b") == r"a\textbackslash{}b"


def test_latex_pm_formats_value_and_uncertainty():
    assert lf.latex_pm(0.0584, 0.0121) == r"$0.058 \pm 0.012$"
    assert lf.latex_pm(-0.02, None, signed=True) == "$-0.020$"
    assert lf.latex_pm(0.5, 0.1, 2, signed=True) == r"$+0.50 \pm 0.10$"
    assert lf.latex_pm(1.5, 0.0, 1) == r"$1.5 \pm 0.0$"            # a computed zero uncertainty is kept


def test_generate_table_default_output_is_unchanged():
    """Backward compatibility: HW4/HW5 tables must come out exactly as before."""
    tex = lf.generate_table([[1, 2], [3, 4]], ["a", "b"], VERBOSE=False)
    assert tex == "\\begin{tabular}{l | l}\n \\hline\na & b \\\\\n \\hline\n1 & 3 \\\\\n \\hline\n2 & 4 \\\\\n \\hline\n\\end{tabular}\n"
    tex = lf.generate_table([[1], [2]], ["a", "b"], caption="C", VERBOSE=False)
    assert tex.startswith("\\begin{table}[h]\n\\centering\n") and tex.endswith("\\caption{C}\n\\end{table}\n")


def test_generate_table_label_and_fit_to_page_options():
    tex = lf.generate_table([[1], [2]], ["a", "b"], caption="C", label="tab:x", fit_to_page=True,
                            VERBOSE=False, align="lr")
    assert "\\caption{C}\n\\label{tab:x}\n\\end{table}" in tex
    assert tex.count("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%") == 1
    assert "\\end{tabular}}\n\\caption" in tex
    lt = lf.generate_table([[1], [2]], ["a", "b"], caption="C", longtable=True, fit_to_page=True, VERBOSE=False)
    assert "resizebox" not in lt                                  # longtable breaks across pages instead


def test_generate_table_writes_the_output_file(tmp_path):
    p = tmp_path / "t.tex"
    tex = lf.generate_table([[1], [2]], ["a", "b"], output_path=str(p), VERBOSE=False)
    assert p.read_text() == tex


@needs_latex
def test_pm_table_with_escapes_compiles(tmp_path):
    tex = lf.generate_table(
        [[r"Full frame ($1512 \times 2016$)", lf.latex_escape("100% & a_b #1")],
         [lf.latex_pm(0.477, 0.514), "0.058"]], ["Region measured", "Median shift (px)"],
        caption=r"Shifts from \texttt{cv2.phaseCorrelate}; $\pm$ is spread.", label="tab:t",
        VERBOSE=False, align="lr")
    r, log = _compile(tmp_path, tex)
    assert r.returncode == 0, r.stdout[-800:]
    assert (tmp_path / "t.pdf").stat().st_size > 1_000


@needs_latex
def test_wide_table_is_shrunk_to_fit_a_letter_page_and_narrow_table_is_not(tmp_path):
    """US letter with 1 in margins leaves 6.5 in of text width. A far wider table must compile
    without an 'Overfull \\hbox' warning when fit_to_page=True; the control (fit_to_page=False)
    must overflow, so the test can really fail."""
    heads = [f"Column number {i} with a long header" for i in range(8)]
    cols = [[f"value {i}-{j} with some text" for i in range(2)] for j in range(8)]
    wide = lambda fit: lf.generate_table(cols, heads, caption="Wide", fit_to_page=fit, VERBOSE=False)
    r, log = _compile(tmp_path, wide(True))
    assert r.returncode == 0 and "Overfull" not in log
    r, log = _compile(tmp_path, wide(False))
    assert "Overfull" in log
    r, log = _compile(tmp_path, lf.generate_table([[1], [2]], ["A", "B"], caption="Narrow",
                                                  fit_to_page=True, VERBOSE=False))
    assert r.returncode == 0 and "Overfull" not in log


@needs_latex
def test_problem2_shift_table_layout_fits_letter_page(tmp_path):
    """The exact layout hw7 prints (long caption, math cells) on a letter page."""
    caption = (r"Shift of frames 1--19 relative to frame 0 from \texttt{cv2.phaseCorrelate} on the full green "
               r"plane and on its DFT-safe center crop. The $\pm$ is the disagreement of scikit-image and ECC "
               "with cv2 (median over frames for the median; at that frame for the largest).")
    tex = lf.generate_table(
        [[r"Full frame ($1512 \times 2016$)", r"DFT-safe crop ($1500 \times 2000$)"],
         [lf.latex_pm(0.477, 0.514), lf.latex_pm(0.058, 0.01)], [lf.latex_pm(0.527, 0.516), lf.latex_pm(0.14, 0.02)]],
        ["Region measured", "Median shift (px)", "Largest shift (px)"], caption=textwrap.fill(caption, 88, break_on_hyphens=False),
        VERBOSE=False, align="lrr", label="tab:hw7_shifts", fit_to_page=True)
    r, log = _compile(tmp_path, tex)
    assert r.returncode == 0 and "Overfull" not in log


@needs_latex
def test_a_percent_sign_must_be_escaped_in_a_caption_because_latex_treats_it_as_a_comment(tmp_path):
    """Regression for a real bug: '30%' in a caption starts a LaTeX comment that swallows the closing brace, so the
    table does not compile; with latex_escape it compiles and the full caption text appears."""
    bad = lf.generate_table([[1], [2]], ["a", "b"], caption="right 30% of the frame", VERBOSE=False)
    good = lf.generate_table([[1], [2]], ["a", "b"], caption=f"right {lf.latex_escape('30%')} of the frame", VERBOSE=False)
    r, _ = _compile(tmp_path, bad)
    assert r.returncode != 0                                                  # the unescaped version breaks the build
    r, _ = _compile(tmp_path, good)
    assert r.returncode == 0
    text = subprocess.run(["pdftotext", "t.pdf", "-"], cwd=tmp_path, capture_output=True, text=True).stdout
    assert "of the frame" in text.replace("\n", " ")
