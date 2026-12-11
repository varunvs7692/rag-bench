"""Multimodal document & image layout analyzer (OpenCV region detection + VLM OCR)."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field

from rag_bench.models import Document


class VisualLayoutReport(BaseModel):
    """Structural layout features detected inside an image or diagram."""

    width: int
    height: int
    edge_density: float
    detected_table_boxes: int
    layout_class: str
    bounding_boxes: list[tuple[int, int, int, int]] = Field(default_factory=list)


def analyze_image_layout(image_path: Path) -> VisualLayoutReport:
    """Detect rectangular regions, table lines, and visual complexity using OpenCV."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not decode image: {image_path}")
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = round(float(np.count_nonzero(edges)) / max(1, height * width), 4)

    # Morphological line detection to identify structured boxes / tables / architecture blocks
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
    )
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 12), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, height // 12)))
    h_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
    grid = cv2.add(h_lines, v_lines)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= 24 and h >= 16:
            boxes.append((int(x), int(y), int(w), int(h)))

    if len(boxes) >= 3:
        layout_class = "tabular_or_architecture_diagram"
    elif edge_density >= 0.05:
        layout_class = "dense_chart_or_screenshot"
    else:
        layout_class = "clean_slide_or_document"

    return VisualLayoutReport(
        width=width,
        height=height,
        edge_density=edge_density,
        detected_table_boxes=len(boxes),
        layout_class=layout_class,
        bounding_boxes=boxes[:20],
    )


async def describe_image_with_vlm(
    image_path: Path,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
) -> str:
    """Send image bytes to an OpenAI-compatible Vision-Language Model for structured OCR."""
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Extract all visible text, tables (as Markdown), and "
                                    "architecture relationships from this technical image."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            },
                        ],
                    }
                ],
            },
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()


async def ingest_image_document(
    image_path: Path,
    caption: str = "",
    vision_api_key: str | None = None,
    vision_base_url: str = "https://api.openai.com/v1",
    vision_model: str = "gpt-4o-mini",
) -> Document:
    """Convert an image/diagram into an indexable RAG Document with layout metadata."""
    layout = analyze_image_layout(image_path)
    extracted = caption.strip()
    if vision_api_key:
        extracted = await describe_image_with_vlm(
            image_path,
            api_key=vision_api_key,
            base_url=vision_base_url,
            model=vision_model,
        )

    title = image_path.stem.replace("_", " ").replace("-", " ").title()
    content = (
        f"# {title} (Visual Document)\n\n"
        f"## Visual Layout Metadata\n"
        f"Resolution: {layout.width}x{layout.height}, class={layout.layout_class}, "
        f"detected_boxes={layout.detected_table_boxes}, edge_density={layout.edge_density}.\n\n"
        f"## Extracted Content\n"
        f"{extracted or 'Visual diagram indexed with structural OpenCV layout telemetry.'}"
    )
    return Document(
        doc_id=f"img_{image_path.stem}",
        title=title,
        content=content,
        source=str(image_path),
        metadata={
            "format": "image",
            "layout_class": layout.layout_class,
            "detected_boxes": str(layout.detected_table_boxes),
        },
    )
