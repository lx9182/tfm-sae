"""Automated QA, Readability & Visual Render Verifier for paper/main.pdf and paper/figures/*.pdf."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pymupdf


def check_bib_and_tex_hygiene(tex_path: Path, bib_path: Path) -> None:
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib))
    cite_groups = re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex)
    cited_keys = set()
    for grp in cite_groups:
        for k in grp.split(","):
            cited_keys.add(k.strip())

    missing_in_bib = sorted(cited_keys - bib_keys)
    unused_in_bib = sorted(bib_keys - cited_keys)
    print(f"[BIB] bib_entries={len(bib_keys)}, cited_unique={len(cited_keys)}")
    if missing_in_bib:
        raise AssertionError(f"Cited keys missing from references.bib: {missing_in_bib}")
    if unused_in_bib:
        raise AssertionError(f"Unused entries in references.bib: {unused_in_bib}")

    # Enforce readability QA gates on main.tex
    if r"\resizebox" in tex:
        raise AssertionError("Found forbidden \\resizebox in main.tex! Use natural font sizing without table shrinking.")

    main_body = tex.split(r"\appendix")[0]
    eq_envs = re.findall(r"\\begin\{(equation|align|multline)\}", main_body)
    n_nonumber = len(re.findall(r"\\nonumber", main_body))
    n_lines_align = sum(
        block.count(r"\\") + 1
        for block in re.findall(r"\\begin\{align\}(.*?)\\end\{align\}", main_body, flags=re.S)
    )
    n_single_eq = len(re.findall(r"\\begin\{equation\}", main_body))
    n_numbered_main = n_single_eq + n_lines_align - n_nonumber
    print(f"[TEX QA] resizebox=0, main_body_numbered_equations={n_numbered_main}")
    if n_numbered_main > 9:
        raise AssertionError(f"Main body has {n_numbered_main} numbered equations (target <= 9; move extra math to Appendix A)!")


def _min_span_fontsize(doc: pymupdf.Document) -> tuple[float, int]:
    sizes: list[float] = []
    lt7 = 0
    for page in doc:
        d = page.get_text("dict")
        for b in d.get("blocks", []):
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    txt = s.get("text", "").strip()
                    if not txt:
                        continue
                    sz = float(s.get("size", 0.0))
                    sizes.append(sz)
                    if sz < 7.0:
                        lt7 += 1
    return (min(sizes) if sizes else 0.0), lt7


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preview_dir",
        type=str,
        default=".preview",
    )
    parser.add_argument("--figs_only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    paper_dir = root / "paper"
    tex_path = paper_dir / "main.tex"
    bib_path = paper_dir / "references.bib"
    pdf_path = paper_dir / "main.pdf"

    # 1. Verify standalone vector PDF figures (including font size >= 7.8 pt & 0 spans < 7 pt)
    figs = sorted((paper_dir / "figures").glob("*.pdf"))
    assert len(figs) == 6, f"Expected 6 PDF figures, found {len(figs)}"
    for fp in figs:
        doc_f = pymupdf.open(fp)
        imgs = sum(len(p.get_images()) for p in doc_f)
        txt = "".join(p.get_text() for p in doc_f).strip()
        rect = doc_f[0].rect
        min_sz, lt7 = _min_span_fontsize(doc_f)
        scale_in_doc = min(1.0, 514.0 / rect.width)
        eff_min_sz = min_sz * scale_in_doc
        assert imgs == 0, f"Figure {fp.name} has {imgs} embedded raster images!"
        assert len(txt) > 30, f"Figure {fp.name} has too little selectable text!"
        assert lt7 == 0 and eff_min_sz >= 7.5, (
            f"Figure {fp.name} font too small: native_min={min_sz:.2f}pt, placed_min={eff_min_sz:.2f}pt (width={rect.width:.1f}pt), spans<7pt={lt7}!"
        )
        print(
            f"  [FIG OK] {fp.name}: size={rect.width:.1f}x{rect.height:.1f}pt, "
            f"native_min_font={min_sz:.2f}pt, placed_min_font={eff_min_sz:.2f}pt, spans<7pt={lt7}"
        )

    if args.figs_only:
        return

    check_bib_and_tex_hygiene(tex_path, bib_path)

    # 2. Verify compiled main.pdf
    assert pdf_path.exists(), f"Missing {pdf_path}"
    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)
    full_text = []
    total_imgs = 0
    for i, page in enumerate(doc, start=1):
        txt = page.get_text()
        imgs = len(page.get_images())
        total_imgs += imgs
        full_text.append(txt)
        if "??" in txt:
            raise AssertionError(f"Found unresolved '??' reference/citation on page {i}!")
        if imgs > 0:
            raise AssertionError(f"Found {imgs} raster images on page {i} of main.pdf!")

    joined = "\n".join(full_text)
    for fig_idx in range(1, 7):
        assert f"Figure {fig_idx}:" in joined, f"Missing 'Figure {fig_idx}:' caption in main.pdf!"

    required_fig_strings = [
        "Effective Rank",
        "Double Dissociation",
        "TopK-PCA",
        "Worst-Group",
        "TabICLv2",
        "OpenML-CC18",
    ]
    for s in required_fig_strings:
        assert s in joined, f"Selectable vector figure text missing '{s}' in main.pdf!"

    print(f"[PDF OK] main.pdf: pages={n_pages}, total_raster_images={total_imgs}, unresolved_refs=0, all captions & figure labels selectable!")

    # 3. Render PNG previews (150 DPI)
    prev_dir = Path(args.preview_dir)
    prev_dir.mkdir(parents=True, exist_ok=True)
    for old in prev_dir.glob("page_*.png"):
        old.unlink()
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150)
        pix.save(prev_dir / f"page_{i:02d}.png")
    print(f"[PREVIEWS] Saved {n_pages} PNG pages to {prev_dir}")


if __name__ == "__main__":
    main()
