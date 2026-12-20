#!/usr/bin/env python3
"""
apply_v4_1_polish.py — Automated Pre-Submission Polish for Measurement_V4_LaTeX.zip (Fixed for Modular LaTeX)
Applies all V4.1 refinements cleanly across every modular .tex file and references.bib
without altering a single experimental number:
  1. Normalizes single-author voice across abstract.tex, methods.tex, and results.tex
     (verifies zero remaining first-person plural pronouns).
  2. Updates Declaration of generative AI in main_measurement.tex to honest, Elsevier-compliant wording.
  3. Appends the metrological d_j / sigma_j physical scale note to Section 4.3 in results.tex
     using proper LaTeX cross-reference Table~\\ref{tab:channels}.
  4. Optionally injects the corrected chronological protocol diagram (fig_v4_chronological_protocol.pdf)
     into Section 3.1 of methods.tex (--protocol-fig).
  5. Optionally appends a public Zenodo/GitHub DOI into Data and code availability (--doi).
  6. Fixes BibTeX metadata in references.bib:
     - [4]  garcia2025: protect {Portugal}
     - [14] niculescu:  capitalize ICML booktitle & remove double space
     - [15] zadrozny:   capitalize KDD booktitle
     - [19] vim:        protect {JCGM} 200:2012 (fixes BibTeX lowercasing to jCGM)
     - [21] uci_ai4i:   add missing author = {Matzka, Stephan}
     - [+]  bengio:     protect {K}-fold
     - [+]  saxena:     normalize initial "Silva Sajin Jose, S."

Usage:
  python apply_v4_1_polish.py --in-zip Measurement_V4_LaTeX.zip --out-zip Measurement_V4_1_LaTeX.zip ^
      --protocol-fig fig_v4_chronological_protocol.pdf [--doi https://doi.org/10.5281/zenodo.XXXXXXX]
"""
from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

NEW_AI_DECL = (
    "During the preparation of this work, the author used generative AI-assisted tools "
    "(OpenAI ChatGPT and Codex) to assist with code revision, verification scripting, "
    "LaTeX formatting, and language editing. All experimental computations, statistical "
    "aggregations, tables, and matplotlib figures were generated deterministically by "
    "Python scripts executed on the released datasets and verified through an independent "
    "clean-directory rerun. After using these tools, the author reviewed, validated, and "
    "edited all methods, code, numerical outputs, references, and text, and takes full "
    "responsibility for the content of the published article."
)

DJ_SCALE_NOTE = (
    " Because $d_j$ reflects 120\\,s operating increments outside labelled leaks, its magnitude "
    "relative to $\\sigma_j$ varies markedly across channels (for example, $3.697\\,\\mathrm{A} "
    "\\approx 1.64\\,\\sigma_j$ for motor current during compressor switching versus "
    "$0.004\\,\\mathrm{bar} \\approx 0.010\\,\\sigma_j$ for DV pressure and "
    "$0.014\\,\\mathrm{bar} \\approx 0.005\\,\\sigma_j$ for TP2 in F4); channel responses "
    "at $\\pm d_j$ should therefore be interpreted jointly with the physical scale ratio "
    "$d_j/\\sigma_j$ in Table~\\ref{tab:channels}."
)

FIG_PROTOCOL_TEX = r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{__FIG_PATH__}
\caption{Disjoint four-role chronological evaluation protocol on MetroPT-3 (forward tests F3 and F4) and the paired frozen-candidate audit across ten models and four selection policies.}
\label{fig:chronological_protocol}
\end{figure}
"""


def patch_all_tex(
    tex_files: list[Path], fig_rel: str | None, doi: str | None
) -> tuple[list[str], dict[str, bool]]:
    log: list[str] = []
    hits: dict[str, bool] = {
        "pdflatex_fonts": False,
        "voice_abstract": False,
        "voice_methods": False,
        "voice_results": False,
        "ai_decl": False,
        "metrology_note": False,
        "protocol_fig": not bool(fig_rel),
        "doi": not bool(doi),
    }

    voice_rules = [
        ("voice_abstract", "We examine this distinction by comparing", "This study examines this distinction by comparing"),
        ("voice_methods", "We compare ten candidates.", "Ten candidate models are compared."),
        (
            "voice_results",
            "We denote clean and minimax selection among plain models by PC and PM.",
            "Clean and minimax selection among plain models are denoted by PC and PM.",
        ),
    ]
    ai_pat = re.compile(
        r"OpenAI ChatGPT and Codex assisted with code revision.*?final text\.",
        flags=re.DOTALL,
    )
    anchor_43 = "The same channel cannot be assigned a single priority across these two events."
    anchor_31 = "Within a run, record identifiers must be disjoint and each role must finish before the next begins."
    anchor_data = "The package distinguishes the earlier diagnostic from the revised evaluation."

    for tf in sorted(tex_files):
        raw = tf.read_text(encoding="utf-8")
        tex = raw

        if "\\documentclass[preprint,12pt]{elsarticle}" in tex and "\\usepackage{lmodern}" not in tex:
            tex = tex.replace(
                "\\documentclass[preprint,12pt]{elsarticle}\n",
                "\\documentclass[preprint,12pt]{elsarticle}\n\\usepackage[T1]{fontenc}\n\\usepackage{lmodern}\n\\setlength{\\belowcaptionskip}{4pt}\n",
                1,
            )
            hits["pdflatex_fonts"] = True
            log.append(f"[FONTS:{tf.name}] Added T1 fontenc + lmodern + belowcaptionskip=4pt for crisp pdflatex layout.")

        for tag, old, new in voice_rules:
            if old in tex:
                tex = tex.replace(old, new, 1)
                hits[tag] = True
                log.append(f"[VOICE:{tf.name}] '{old}' -> '{new}'")

        if ai_pat.search(tex):
            tex = ai_pat.sub(NEW_AI_DECL, tex, count=1)
            hits["ai_decl"] = True
            log.append(f"[AI-DECL:{tf.name}] Updated Declaration of generative AI to Elsevier-compliant wording.")

        if anchor_43 in tex and "ratio $d_j/\\sigma_j$" not in tex:
            tex = tex.replace(anchor_43, anchor_43 + DJ_SCALE_NOTE, 1)
            hits["metrology_note"] = True
            log.append(f"[METROLOGY:{tf.name}] Added d_j/sigma_j physical scale note with Table~\\ref{{tab:channels}}.")

        if fig_rel and anchor_31 in tex and "fig_v4_chronological_protocol.pdf" not in tex:
            fig_block = FIG_PROTOCOL_TEX.replace("__FIG_PATH__", fig_rel)
            tex = tex.replace(
                anchor_31,
                anchor_31
                + " Figure~\\ref{fig:chronological_protocol} summarizes the temporal role layout and paired audit pipeline.\n"
                + fig_block,
                1,
            )
            hits["protocol_fig"] = True
            log.append(f"[FIGURE:{tf.name}] Inserted {fig_rel} into Section 3.1.")

        if doi and anchor_data in tex and doi not in tex:
            tex = tex.replace(
                anchor_data,
                anchor_data + f" The archived reproducibility package is publicly available at \\url{{{doi}}}.",
                1,
            )
            hits["doi"] = True
            log.append(f"[DOI:{tf.name}] Appended public archive URL ({doi}).")

        if tex != raw:
            tf.write_text(tex, encoding="utf-8")

    # Verify zero remaining first-person plural pronouns across all .tex files
    remaining_plural = []
    for tf in sorted(tex_files):
        for lineno, line in enumerate(tf.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\b(We|we|Our|our|us)\b", line):
                remaining_plural.append(f"{tf.name}:{lineno}: {line.strip()}")
    if remaining_plural:
        raise RuntimeError("Remaining first-person plural occurrences:\n" + "\n".join(remaining_plural))
    log.append("[VERIFY-VOICE] 0 first-person plural pronouns remaining across all .tex files.")

    missing = [k for k, ok in hits.items() if not ok]
    if missing:
        raise RuntimeError(f"Expected LaTeX patches did not match: {missing}")

    return log, hits


def patch_bib(bib: str) -> tuple[str, list[str]]:
    log: list[str] = []
    hits = {
        "bib_21_ai4i": False,
        "bib_19_jcgm": False,
        "bib_04_portugal": False,
        "bib_14_icml": False,
        "bib_15_kdd": False,
        "bib_bengio_kfold": False,
        "bib_saxena_initial": False,
    }

    entries = re.split(r"(?=@\w+\s*\{)", bib)
    fixed_entries = []
    for ent in entries:
        if "C5HS5C" in ent and not re.search(r"\bauthor\s*=", ent, flags=re.IGNORECASE):
            ent = re.sub(r"(@\w+\s*\{[^,\n]+,\s*\n)", r"\1  author       = {Matzka, Stephan},\n", ent, count=1)
            hits["bib_21_ai4i"] = True
            log.append("[BIB-21] Added missing author = {Matzka, Stephan} to UCI AI4I 2020 entry.")

        if "200:2012" in ent and "{JCGM}" not in ent:
            new_ent = re.sub(r"\b[jJ]CGM 200:2012", "{JCGM} 200:2012", ent, count=1)
            if new_ent != ent:
                ent = new_ent
                hits["bib_19_jcgm"] = True
                log.append("[BIB-19] Protected {JCGM} 200:2012 in @manual{vim}.")

        if "s41598-025-08084-1" in ent and "Portugal" in ent and "{Portugal}" not in ent:
            ent = ent.replace("Portugal", "{Portugal}", 1)
            hits["bib_04_portugal"] = True
            log.append("[BIB-04] Protected capitalization of {Portugal} in title.")

        if "1102351.1102430" in ent and "international conference on Machine learning" in ent:
            ent = re.sub(
                r"international conference on Machine learning\s+-\s+ICML '05",
                "International Conference on Machine Learning (ICML '05)",
                ent,
                count=1,
            )
            hits["bib_14_icml"] = True
            log.append("[BIB-14] Standardized ICML booktitle capitalization and spacing.")

        if "775047.775151" in ent and "eighth ACM SIGKDD international conference on Knowledge discovery and data mining" in ent:
            ent = ent.replace(
                "eighth ACM SIGKDD international conference on Knowledge discovery and data mining",
                "Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining",
                1,
            )
            hits["bib_15_kdd"] = True
            log.append("[BIB-15] Standardized KDD booktitle capitalization.")

        if "@article{bengio" in ent and "K-fold" in ent and "{K}-fold" not in ent:
            ent = ent.replace("K-fold", "{K}-fold", 1)
            hits["bib_bengio_kfold"] = True
            log.append("[BIB-BENGIO] Protected {K}-fold capitalization.")

        if "@article{saxena" in ent and "Silva Sajin Jose, S and" in ent:
            ent = ent.replace("Silva Sajin Jose, S and", "Silva Sajin Jose, S. and", 1)
            hits["bib_saxena_initial"] = True
            log.append("[BIB-SAXENA] Normalized author initial 'Silva Sajin Jose, S.'.")

        fixed_entries.append(ent)

    missing = [k for k, ok in hits.items() if not ok]
    if missing:
        raise RuntimeError(f"Expected BibTeX patches did not match: {missing}")

    return "".join(fixed_entries), log


def verify_citations(tex_files: list[Path], bib_files: list[Path]) -> str:
    bib_keys = [
        k
        for bf in bib_files
        for k in re.findall(r"@\w+\{([^,]+),", bf.read_text(encoding="utf-8"))
    ]
    cited = {
        k.strip()
        for tf in tex_files
        for s in re.findall(r"\\cite\{([^}]+)\}", tf.read_text(encoding="utf-8"))
        for k in s.split(",")
    }
    if len(bib_keys) != len(set(bib_keys)):
        raise RuntimeError("Duplicate keys detected in references.bib!")
    if set(bib_keys) != cited:
        raise RuntimeError(
            f"Citation mismatch! Uncited={set(bib_keys)-cited}, Undefined={cited-set(bib_keys)}"
        )
    return f"[VERIFY-CITE] 1-to-1 citation parity confirmed ({len(bib_keys)}/{len(cited)} keys)."


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply V4.1 pre-submission polish to Measurement_V4_LaTeX.zip")
    parser.add_argument("--in-zip", type=Path, required=True, help="Path to Measurement_V4_LaTeX.zip")
    parser.add_argument("--out-zip", type=Path, default=Path("Measurement_V4_1_LaTeX.zip"), help="Output polished ZIP")
    parser.add_argument("--protocol-fig", type=Path, default=None, help="Optional fig_v4_chronological_protocol.pdf to bundle")
    parser.add_argument("--doi", type=str, default=None, help="Optional Zenodo/GitHub archive URL to add")
    args = parser.parse_args()

    all_logs: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(args.in_zip, "r") as zf:
            zf.extractall(tmp_dir)

        tex_files = list(tmp_dir.rglob("*.tex"))
        bib_files = list(tmp_dir.rglob("*.bib"))
        if not tex_files:
            raise RuntimeError("No .tex files found inside input ZIP!")
        if not bib_files:
            raise RuntimeError("No .bib files found inside input ZIP!")

        main_candidates = [p for p in tex_files if p.name == "main_measurement.tex"]
        root_tex_dir = main_candidates[0].parent if main_candidates else tex_files[0].parent

        fig_rel: str | None = None
        if args.protocol_fig:
            if not args.protocol_fig.exists():
                raise FileNotFoundError(f"Protocol figure not found: {args.protocol_fig}")
            fig_subdir = root_tex_dir / "figures"
            dest_dir = fig_subdir if fig_subdir.is_dir() else root_tex_dir
            shutil.copy2(args.protocol_fig, dest_dir / "fig_v4_chronological_protocol.pdf")
            fig_rel = (
                "figures/fig_v4_chronological_protocol.pdf"
                if dest_dir == fig_subdir
                else "fig_v4_chronological_protocol.pdf"
            )

        t_logs, _ = patch_all_tex(tex_files, fig_rel=fig_rel, doi=args.doi)
        all_logs.extend(t_logs)

        for bf in bib_files:
            raw_bib = bf.read_text(encoding="utf-8")
            patched_bib, b_logs = patch_bib(raw_bib)
            bf.write_text(patched_bib, encoding="utf-8")
            all_logs.extend(b_logs)

        all_logs.append(verify_citations(tex_files, bib_files))

        with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for p in sorted(tmp_dir.rglob("*")):
                if p.is_file():
                    zout.write(p, p.relative_to(tmp_dir))

    print(f"SUCCESS -> {args.out_zip}")
    for ln in all_logs:
        print(" ", ln)


if __name__ == "__main__":
    main()
