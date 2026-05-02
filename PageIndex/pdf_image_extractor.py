"""
pdf_image_extractor.py
Converts PDF pages to JPEG images for Vision RAG.
Uses PyMuPDF (pymupdf) for high-fidelity rendering.
Results are cached on disk — idempotent after first run.
"""

import os
import glob
import pymupdf


def extract_pdf_page_images(pdf_path, output_dir=None, dpi=200, jpg_quality=90, force=False):
    """
    Render all pages of a PDF to JPEG images.

    Parameters
    ----------
    pdf_path    : path to the PDF file
    output_dir  : folder for output images (default: images/<pdf_stem>/)
    dpi         : rendering resolution (200 recommended for NCERT)
    jpg_quality : JPEG compression quality (85-95 recommended)
    force       : if True, re-render even if images already exist

    Returns
    -------
    page_images : dict {1-based_page_number: image_path}
    total_pages : int
    """
    if output_dir is None:
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        output_dir = os.path.join("images", stem)

    os.makedirs(output_dir, exist_ok=True)

    # Check for existing images
    existing = sorted(glob.glob(os.path.join(output_dir, "page_*.jpg")))
    if existing and not force:
        page_images = {i + 1: p for i, p in enumerate(existing)}
        total_pages = len(page_images)
        print(f"[ImageExtractor] Loaded {total_pages} existing images from {output_dir}/")
        return page_images, total_pages

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    page_images = {}
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    print(f"[ImageExtractor] Extracting {total_pages} pages at {dpi} DPI...")
    for page_num in range(total_pages):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB)
        img_path = os.path.join(output_dir, f"page_{page_num + 1:04d}.jpg")
        pix.save(img_path, output="jpeg", jpg_quality=jpg_quality)
        page_images[page_num + 1] = img_path

        if (page_num + 1) % 20 == 0:
            print(f"[ImageExtractor]   {page_num + 1}/{total_pages} pages done")

    doc.close()
    print(f"[ImageExtractor] Done — {total_pages} images in {output_dir}/")
    return page_images, total_pages


def load_existing_images(output_dir):
    """
    Reload pre-extracted page images from disk.

    Parameters
    ----------
    output_dir : folder containing page_*.jpg files

    Returns
    -------
    page_images : dict {1-based_page_number: image_path}
    total_pages : int
    """
    files = sorted(glob.glob(os.path.join(output_dir, "page_*.jpg")))
    if not files:
        raise FileNotFoundError(
            f"No page images found in {output_dir}/. Run extract_pdf_page_images() first."
        )
    page_images = {i + 1: f for i, f in enumerate(files)}
    return page_images, len(page_images)
