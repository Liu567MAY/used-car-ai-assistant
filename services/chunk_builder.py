from langchain_text_splitters import RecursiveCharacterTextSplitter

import config.rag_conf as config


def structural_chunk(
    blocks: list[dict],
    max_chunk_size: int | None = None,
    small_chunk_size: int | None = None,
) -> list[dict]:
    max_chunk_size = max_chunk_size or config.big_chunk_size
    small_chunk_size = small_chunk_size or config.small_chunk_size
    groups = _group_by_heading(blocks)
    chunks: list[dict] = []

    for group in groups:
        full_text = _build_chunk_text(group)
        if not full_text.strip():
            continue

        big_texts = [full_text]
        if len(full_text) > max_chunk_size:
            big_texts = _split_text(full_text, max_chunk_size, getattr(config, "big_chunk_overlap", 0))

        for big_text in big_texts:
            big_idx = len(chunks)
            chunks.append(
                {
                    "content": big_text,
                    "chunk_type": "big",
                    "heading_path": group["heading_path"],
                    "page": group["page"],
                    "images": group["images"],
                    "parent_idx": None,
                }
            )

            if len(big_text) > small_chunk_size:
                for small_text in _split_text(
                    big_text,
                    small_chunk_size,
                    getattr(config, "small_chunk_overlap", 0),
                ):
                    chunks.append(
                        {
                            "content": small_text,
                            "chunk_type": "small",
                            "heading_path": group["heading_path"],
                            "page": group["page"],
                            "images": group["images"],
                            "parent_idx": big_idx,
                        }
                    )

    return chunks


def _group_by_heading(blocks: list[dict]) -> list[dict]:
    groups: list[dict] = []
    current_path: list[str] = []
    current_texts: list[str] = []
    current_page = 0
    current_images: list[dict] = []

    def flush_group():
        if current_texts or current_images:
            groups.append(
                {
                    "heading_path": list(current_path),
                    "text": "\n".join(current_texts),
                    "page": current_page,
                    "images": list(current_images),
                }
            )

    for block in blocks:
        block_type = block.get("type")
        if block_type == "heading":
            flush_group()
            current_texts = []
            current_images = []

            level = max(int(block.get("level") or 1), 1)
            current_path = current_path[: level - 1]
            current_path.append((block.get("text") or "").strip())
            current_page = int(block.get("page") or current_page or 0)
            current_images.extend(_normalize_images(block.get("images", [])))
            continue

        if block_type in ("paragraph", "table"):
            text = (block.get("text") or "").strip()
            if text:
                current_texts.append(text)
            current_page = int(block.get("page") or current_page or 0)
            current_images.extend(_normalize_images(block.get("images", [])))
        elif block_type == "image":
            current_page = int(block.get("page") or current_page or 0)
            current_images.extend(_normalize_images(block.get("images", [])))
            if not current_texts:
                current_texts.append("[Image]")

    flush_group()

    if not groups and (current_texts or current_images):
        groups.append(
            {
                "heading_path": [],
                "text": "\n".join(current_texts),
                "page": current_page,
                "images": list(current_images),
            }
        )

    return groups


def _build_chunk_text(group: dict) -> str:
    heading_path = [h for h in group.get("heading_path", []) if h]
    text = (group.get("text") or "").strip()
    if heading_path:
        return f"{' > '.join(heading_path)}\n\n{text}".strip()
    return text


def _split_text(text: str, chunk_size: int, chunk_overlap: int = 0) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, max(chunk_size - 1, 0)),
        separators=config.separators,
        length_function=len,
    )
    return splitter.split_text(text)


def _normalize_images(images: list) -> list[dict]:
    normalized = []
    for image in images or []:
        if isinstance(image, dict):
            normalized.append({"path": image.get("path", ""), "caption": image.get("caption", "")})
        else:
            normalized.append({"path": str(image), "caption": ""})
    return normalized
