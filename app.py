import os
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

from flask import Flask, render_template, request, redirect, url_for, flash

import fitz  # PyMuPDF
from PIL import Image

import camelot
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# ---------------- CONFIG ----------------

BASE_DIR = Path(__file__).resolve().parent

# Source folder where your PDFs already exist
PDF_SRC_DIR = BASE_DIR / "ai_pdfs"        # <--- put your PDFs here
IMG_DIR = BASE_DIR / "static" / "pdf_images"

PDF_SRC_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")  # None for local
QDRANT_COLLECTION = "pdf_multimodal"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"  # smaller BLIP

# ---------------- INIT APP & MODELS ----------------

app = Flask(__name__)
app.secret_key = "super-secret-key-change-me"  # for flash messages

device = "cuda" if torch.cuda.is_available() else "cpu"

print("🔹 Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL_NAME)

print("🔹 Loading BLIP model...")
blip_processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
blip_model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_NAME).to(device)

print("🔹 Connecting to Qdrant...")
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def ensure_collection():
    dim = embedder.get_sentence_embedding_dimension()
    try:
        exists = client.collection_exists(QDRANT_COLLECTION)
    except Exception:
        try:
            collections = [c.name for c in client.get_collections().collections]
            exists = QDRANT_COLLECTION in collections
        except Exception:
            exists = False

    if not exists:
        print(f"🔹 Collection '{QDRANT_COLLECTION}' not found — creating...")
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
            ),
        )
        print(f"✅ Created collection '{QDRANT_COLLECTION}' with dim={dim}")
    else:
        print(f"✅ Collection '{QDRANT_COLLECTION}' already exists")


ensure_collection()

# ---------------- HELPER FUNCTIONS ----------------


def caption_image(path: Path, prompt: Optional[str] = None) -> str:
    image = Image.open(path).convert("RGB")

    if prompt:
        inputs = blip_processor(image, prompt, return_tensors="pt").to(device)
    else:
        inputs = blip_processor(image, return_tensors="pt").to(device)

    out = blip_model.generate(**inputs, max_new_tokens=64)
    caption = blip_processor.decode(out[0], skip_special_tokens=True)
    return caption


def extract_pdf_elements(path: Path, doc_id: str) -> List[Dict[str, Any]]:
    """
    Extract text & images from PDF.

    - Text: grouped by block into full sentences/paragraphs (not per span)
    - Headings vs body: based on relative font size + bold
    - Images:
      - embedded images as-is
      - page snapshot if no embedded images (for vector charts)
    """
    print(f"🔹 Extracting (text+images) from PDF: {path}")
    doc = fitz.open(path)
    elements: List[Dict[str, Any]] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1

        page_dict = page.get_text("dict")

        # -------- average font size across page (for heading detection) --------
        all_spans = []
        for block in page_dict.get("blocks", []):
            if block["type"] != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    all_spans.append(span)

        avg_page_size = (
            sum(span.get("size", 0) for span in all_spans) / len(all_spans)
            if all_spans
            else 0
        )

        # ---------- TEXT (grouped per block) ----------
        for block in page_dict.get("blocks", []):
            if block["type"] != 0:  # 0 = text
                continue

            block_spans = []
            block_lines = []

            for line in block.get("lines", []):
                line_spans = line.get("spans", [])
                block_spans.extend(line_spans)

                line_text = "".join(s["text"] for s in line_spans).strip()
                if line_text:
                    block_lines.append(line_text)

            if not block_lines:
                continue

            # full paragraph text = join all lines in the block
            paragraph = " ".join(block_lines).strip()
            if not paragraph:
                continue

            # font stats for this block
            sizes = [s.get("size", 0) for s in block_spans]
            avg_block_size = sum(sizes) / len(sizes) if sizes else 0

            is_bold_any = any(
                ("Bold" in s.get("font", "")) or (s.get("flags", 0) & 2 != 0)
                for s in block_spans
            )

            # simple heading heuristic:
            #  - larger than page avg
            #  - OR bold and short text
            is_heading = (
                    (avg_page_size > 0 and avg_block_size >= 1.15 * avg_page_size)
                    or (is_bold_any and len(paragraph) < 150)
            )

            etype = "text_heading" if is_heading else "text_body"

            elements.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "type": etype,
                    "content": paragraph,
                    "raw_text": paragraph,
                    "image_relpath": None,
                }
            )

        # ---------- EMBEDDED IMAGES ----------
        img_list = page.get_images(full=True)
        had_embedded_images = False

        for img_idx, img in enumerate(img_list):
            had_embedded_images = True
            xref = img[0]
            base_image = doc.extract_image(xref)
            img_bytes = base_image["image"]
            img_ext = base_image.get("ext", "png")

            doc_img_dir = IMG_DIR / doc_id
            doc_img_dir.mkdir(parents=True, exist_ok=True)

            img_filename = f"page{page_num}_img{img_idx}.{img_ext}"
            img_out_path = doc_img_dir / img_filename

            with open(img_out_path, "wb") as f:
                f.write(img_bytes)

            relpath = Path("pdf_images") / doc_id / img_filename

            elements.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "type": "image_raw",
                    "content": "",
                    "raw_text": "",
                    "image_relpath": str(relpath).replace("\\", "/"),
                }
            )

        # ---------- PAGE SNAPSHOT (for vector charts) ----------
        # ---------- PAGE SNAPSHOT (for vector charts) ----------
        # always render a full-page snapshot so vector charts are captured
        doc_img_dir = IMG_DIR / doc_id
        doc_img_dir.mkdir(parents=True, exist_ok=True)

        mat = fitz.Matrix(2, 2)  # x2 resolution
        pix = page.get_pixmap(matrix=mat, alpha=False)

        img_filename = f"page{page_num}_snapshot.png"
        img_out_path = doc_img_dir / img_filename
        pix.save(img_out_path)

        relpath = Path("pdf_images") / doc_id / img_filename

        elements.append(
            {
                "doc_id": doc_id,
                "page": page_num,
                "type": "image_page_snapshot",
                "content": "",
                "raw_text": "",
                "image_relpath": str(relpath).replace("\\", "/"),
            }
        )


    doc.close()
    return elements



def extract_tables(path: Path, doc_id: str) -> List[Dict[str, Any]]:
    """
    Extract tables using Camelot and turn rows into structured 'table_metric' elements.
    Works for text-based tables (not scanned images).
    """
    print(f"🔹 Extracting tables from PDF: {path}")
    elements: List[Dict[str, Any]] = []

    try:
        tables = camelot.read_pdf(
            str(path),
            pages="all",
            flavor="lattice",
            suppress_stdout=True,  # hide Ghostscript noise
        )
    except Exception as e:
        print(f"⚠️ Camelot failed on {path}: {e}")
        return elements

    for t_idx, table in enumerate(tables):
        df = table.df  # pandas DataFrame; first row usually header

        try:
            page_str = str(table.page) if table.page is not None else ""
            page_num = int(page_str.split(",")[0]) if page_str else None
        except Exception:
            page_num = None

        if df.empty or df.shape[1] < 2:
            continue

        header = df.iloc[0].tolist()
        years = header[1:]

        for row_idx in range(1, len(df)):
            metric = str(df.iloc[row_idx, 0]).strip()
            if not metric:
                continue

            for col_idx, year in enumerate(years, start=1):
                raw_val = str(df.iloc[row_idx, col_idx]).strip()
                if raw_val == "" or raw_val.lower() in {"nan", "none", "-"}:
                    continue

                clean = raw_val.replace(",", "")
                is_negative = clean.startswith("(") and clean.endswith(")")
                clean = clean.strip("()").strip()
                value_num: Optional[float]
                try:
                    value_num = float(clean)
                    if is_negative:
                        value_num = -value_num
                except ValueError:
                    value_num = None

                text = f"{metric} in {year} is {raw_val}."

                elements.append(
                    {
                        "doc_id": doc_id,
                        "page": page_num,
                        "type": "table_metric",
                        "table_id": f"{doc_id}_t{t_idx}",
                        "row": row_idx,
                        "col": col_idx,
                        "metric": metric,
                        "year": str(year),
                        "value_raw": raw_val,
                        "value_num": value_num,
                        "content": text,
                        "raw_text": text,
                        "image_relpath": None,
                    }
                )

    print(f"   ➜ Extracted {len(elements)} structured table cells")
    return elements


def enrich_images_with_blip(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("🔹 Running BLIP on images...")
    for el in elements:
        if el["type"] in ("image_raw", "image_page_snapshot"):
            rel = el["image_relpath"]
            img_path = IMG_DIR.parent / rel  # static/ + rel path

            try:
                base_caption = caption_image(img_path)
                chart_prompt = (
                    "This is a figure. If it is a chart or graph, "
                    "describe axes, units, trends, and key values. "
                    "If not, just describe the image clearly."
                )
                detailed_caption = caption_image(img_path, chart_prompt)
                combined = base_caption + " " + detailed_caption

                lower = combined.lower()
                if any(
                        w in lower for w in ["chart", "graph", "bar chart", "line chart", "pie chart"]
                ):
                    etype = "image_chart"
                else:
                    etype = "image_figure"

                el["type"] = etype
                el["content"] = combined
                el["raw_text"] = combined
            except Exception as e:
                print(f"⚠️ BLIP failed on image {img_path}: {e}")
                el["type"] = "image_figure"
                el["content"] = "Image could not be captioned due to an error."
                el["raw_text"] = el["content"]

    return elements


def index_elements_qdrant(elements: List[Dict[str, Any]]):
    print("🔹 Indexing elements into Qdrant...")
    valid_elements = [el for el in elements if el.get("content")]
    if not valid_elements:
        print("⚠️ No content to index")
        return

    texts = [el["content"] for el in valid_elements]
    vectors = embedder.encode(texts, batch_size=16, show_progress_bar=False)

    points = []
    for vec, el in zip(vectors, valid_elements):
        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vec.tolist(),
                payload=el,
            )
        )

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    print(f"✅ Indexed {len(points)} elements")


def ingest_pdf(file_path: Path):
    doc_id = file_path.stem
    print("\n==============================")
    print(f"📄 Ingesting {file_path.name} (doc_id={doc_id})")

    text_and_images = extract_pdf_elements(file_path, doc_id)
    text_and_images = enrich_images_with_blip(text_and_images)

    table_elements = extract_tables(file_path, doc_id)

    all_elements = text_and_images + table_elements
    index_elements_qdrant(all_elements)


def ingest_all_pdfs() -> int:
    pdf_files = sorted(PDF_SRC_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"⚠️ No PDFs found in {PDF_SRC_DIR}")
        return 0

    count = 0
    for pdf in pdf_files:
        ingest_pdf(pdf)
        count += 1
    return count


def search_qdrant(query: str, top_k: int = 10):
    q_vec = embedder.encode([query])[0].tolist()
    res = client.search(
        collection_name=QDRANT_COLLECTION,
        query_vector=q_vec,
        limit=top_k,
        with_payload=True,
    )
    return res


# ---------------- FLASK ROUTES ----------------


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", pdf_folder=str(PDF_SRC_DIR))


@app.route("/sync", methods=["POST"])
def sync():
    count = ingest_all_pdfs()
    if count == 0:
        flash(f"No PDFs found in folder: {PDF_SRC_DIR}")
    else:
        flash(f"Synced and indexed {count} PDF(s) from: {PDF_SRC_DIR}")
    return redirect(url_for("index"))


@app.route("/search", methods=["POST"])
def search():
    query = request.form.get("query", "").strip()
    if not query:
        flash("Please enter a search query.")
        return redirect(url_for("index"))

    results = search_qdrant(query, top_k=10)

    # Try to produce a direct numeric answer from the best table cell
    direct_answer = None
    for r in results:
        p = r.payload
        if p.get("type") == "table_metric":
            metric = p.get("metric")
            year = p.get("year")
            value_raw = p.get("value_raw")
            doc_id = p.get("doc_id")
            page = p.get("page")
            direct_answer = (
                f"{metric} in {year} is {value_raw} "
                f"(from {doc_id}, page {page})."
            )
            break

    hits = []
    for r in results:
        p = r.payload
        hits.append(
            {
                "score": r.score,
                "doc_id": p.get("doc_id"),
                "page": p.get("page"),
                "type": p.get("type"),
                "content": p.get("content", ""),
                "image_relpath": p.get("image_relpath"),
            }
        )

    return render_template(
        "index.html",
        query=query,
        hits=hits,
        pdf_folder=str(PDF_SRC_DIR),
        direct_answer=direct_answer,
    )


if __name__ == "__main__":
    # use_reloader=False so models are not loaded twice
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
