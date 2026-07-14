import io
import logging
import os
from pathlib import Path

import config.rag_conf as config

logger = logging.getLogger(__name__)

IMAGE_FORMAT_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "TIFF": ".tiff",
    "BMP": ".bmp",
    "GIF": ".gif",
    "JPEG2000": ".jp2",
}


def parse(filename: str, content: bytes, doc_id: str | None = None) -> list[dict]:
    ext = Path(filename).suffix.lower()
    doc_id = doc_id or Path(filename).stem
    if ext == ".pdf":
        return parse_pdf(content, doc_id)
    if ext == ".docx":
        return parse_docx(content, doc_id)
    raise ValueError(f"Unsupported structured file type: {ext}")


def parse_pdf(content: bytes, doc_id: str) -> list[dict]:
    try:
        import pdfplumber
    except ImportError as exc:
        raise ValueError("PDF parsing requires pdfplumber>=0.10") from exc

    blocks: list[dict] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1
            page_blocks = _extract_pdf_text_blocks(page, page_num)
            blocks.extend(page_blocks)

            for table in page.extract_tables() or []:
                table_text = _format_table(table)
                if table_text.strip():
                    blocks.append(_block("table", table_text, page_num))

            images = _extract_pdf_page_images(page, doc_id, page_num)
            if images:
                _attach_images_to_current_page(blocks, images, page_num)
    return blocks


def parse_docx(content: bytes, doc_id: str) -> list[dict]:
    try:
        import docx
    except ImportError as exc:
        raise ValueError("DOCX parsing requires python-docx>=1.1") from exc

    document = docx.Document(io.BytesIO(content))
    blocks: list[dict] = []
    image_counter = 0

    for para in document.paragraphs:
        text = para.text.strip()
        images, image_counter = _extract_docx_inline_images(document, para, doc_id, image_counter)
        if not text and not images:
            continue

        style_name = para.style.name if para.style is not None else ""
        if text and style_name.startswith("Heading"):
            blocks.append(_block("heading", text, 0, _heading_level(style_name), images))
        elif text:
            blocks.append(_block("paragraph", text, 0, 0, images))
        else:
            _attach_images_to_last_block(blocks, images)

    for table in document.tables:
        table_text = _format_docx_table(table)
        if table_text.strip():
            blocks.append(_block("table", table_text, 0))

    return blocks


def save_image(image_bytes: bytes, doc_id: str, page_num: int, img_idx: int, ext: str = ".png") -> str:
    image_bytes, ext = _prepare_image_bytes(image_bytes, ext)
    save_dir = Path(getattr(config, "image_save_dir", "./uploaded_images")) / doc_id
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = f"page{page_num}_img{img_idx}{_normalize_ext(ext)}"
    path = save_dir / filename
    path.write_bytes(image_bytes)
    return os.path.normpath(str(path))


def _prepare_image_bytes(image_bytes: bytes, fallback_ext: str = ".png") -> tuple[bytes, str]:
    try:
        from PIL import Image
    except ImportError:
        return image_bytes, _normalize_ext(fallback_ext)

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image_format = (image.format or "").upper()
            detected_ext = IMAGE_FORMAT_EXTENSIONS.get(image_format)
            if detected_ext:
                return image_bytes, detected_ext

            converted = io.BytesIO()
            image.convert("RGB").save(converted, format="PNG")
            return converted.getvalue(), ".png"
    except Exception:
        return image_bytes, _normalize_ext(fallback_ext)


def _normalize_ext(ext: str | None) -> str:
    ext = (ext or ".png").strip().lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    return ext


def _extract_pdf_text_blocks(page, page_num: int) -> list[dict]:
    words = page.extract_words(extra_attrs=["fontname", "size"]) or []
    if not words:
        text = (page.extract_text() or "").strip()
        return [_block("paragraph", text, page_num)] if text else []

    lines = _group_words_into_lines(words)
    if not lines:
        return []

    sizes = [line["avg_size"] for line in lines]
    base_size = max(set(sizes), key=sizes.count)
    sorted_sizes = sorted(set(sizes), reverse=True)
    size_to_level = {size: idx + 1 for idx, size in enumerate(sorted_sizes[:3])}

    blocks = []
    for line in lines:
        text = line["text"].strip()
        if not text:
            continue
        if line["avg_size"] > base_size * 1.2 and line["avg_size"] in size_to_level:
            blocks.append(_block("heading", text, page_num, size_to_level[line["avg_size"]]))
        else:
            blocks.append(_block("paragraph", text, page_num))
    return blocks


def _group_words_into_lines(words: list[dict]) -> list[dict]:
    rows: list[list[dict]] = []
    for word in sorted(words, key=lambda item: (round(float(item.get("top", 0)), 1), float(item.get("x0", 0)))):
        top = float(word.get("top", 0))
        if not rows or abs(float(rows[-1][0].get("top", 0)) - top) > 3:
            rows.append([word])
        else:
            rows[-1].append(word)

    lines = []
    for row in rows:
        text = " ".join(str(word.get("text", "")) for word in row).strip()
        sizes = [float(word.get("size", 0)) for word in row if word.get("size") is not None]
        lines.append({"text": text, "avg_size": round(sum(sizes) / len(sizes), 2) if sizes else 0})
    return lines


def _extract_pdf_page_images(page, doc_id: str, page_num: int) -> list[dict]:
    images = []
    for idx, image in enumerate(page.images or []):
        stream = image.get("stream")
        if stream is None:
            continue
        try:
            image_bytes = stream.get_data()
        except Exception:
            continue
        if not image_bytes:
            continue
        try:
            path = save_image(image_bytes, doc_id, page_num, idx)
        except Exception as exc:
            logger.warning("skip PDF image page=%s index=%s: %s", page_num, idx, exc)
            continue
        images.append({"path": path, "caption": ""})
    return images


def _extract_docx_inline_images(document, paragraph, doc_id: str, image_counter: int) -> tuple[list[dict], int]:
    images = []
    seen_rel_ids = set()
    for run in paragraph.runs:
        for blip in run._element.xpath(".//*[local-name()='blip']"):
            rel_id = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
            if not rel_id or rel_id in seen_rel_ids:
                continue
            seen_rel_ids.add(rel_id)
            part = document.part.related_parts.get(rel_id)
            if part is None:
                continue
            ext = Path(getattr(part, "partname", "")).suffix or ".png"
            path = save_image(part.blob, doc_id, 0, image_counter, ext)
            image_counter += 1
            images.append({"path": path, "caption": ""})
    return images, image_counter


def _format_table(table: list[list]) -> str:
    return "\n".join(" | ".join(str(cell).strip() if cell else "" for cell in row) for row in table)


def _format_docx_table(table) -> str:
    rows = []
    for row in table.rows:
        rows.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(rows)


def _heading_level(style_name: str) -> int:
    try:
        return max(1, int(style_name.replace("Heading", "").strip()))
    except ValueError:
        return 1


def _block(block_type: str, text: str, page: int, level: int = 0, images: list | None = None) -> dict:
    return {
        "type": block_type,
        "text": text,
        "page": page,
        "level": level,
        "images": images or [],
    }


def _attach_images_to_last_block(blocks: list[dict], images: list[dict]) -> None:
    if blocks:
        blocks[-1].setdefault("images", []).extend(images)


def _attach_images_to_current_page(blocks: list[dict], images: list[dict], page_num: int) -> None:
    for block in reversed(blocks):
        if int(block.get("page") or 0) == page_num:
            block.setdefault("images", []).extend(images)
            return

    blocks.append(_block("image", "", page_num, 0, images))
