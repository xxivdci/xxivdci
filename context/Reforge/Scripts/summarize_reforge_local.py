# scripts/summarize_reforge_local.py
# Summarize a single Reforge course folder (map -> reduce) using Ollama + LangChain.
# Robust JSON parsing, safe validation, per-course outputs.

from __future__ import annotations
from pathlib import Path
import argparse, json, re, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional
from tqdm import tqdm

from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document

# ----------------- Config -----------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "mistral:7b-instruct"
CHUNK_SIZE = 2500
CHUNK_OVERLAP = 250
DEFAULT_CONCURRENCY = 2
NUM_CTX = 4096
# -----------------------------------------


def read_text(p: Path) -> str:
    for enc in ("utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return p.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return p.read_bytes().decode("utf-8", errors="ignore")


def load_docs(course_dir: Path) -> List[Document]:
    paths = list(course_dir.rglob("*.txt")) + list(course_dir.rglob("*.md"))
    docs: List[Document] = []
    for p in tqdm(paths, desc="Loading files"):
        if any(part == ".venv" for part in p.parts):
            continue
        try:
            text = read_text(p)
        except Exception as e:
            print(f"[skip] {p} :: {e}")
            continue

        # Metadata from path segments
        parts = list(p.relative_to(course_dir).parts)
        course = course_dir.name
        module = parts[0] if len(parts) >= 1 else None
        submodule = parts[1] if len(parts) >= 2 else None
        lesson = p.stem

        md = {
            "course": course,
            "module": module,
            "submodule": submodule,
            "lesson": lesson,
            "source": str(p),
        }
        docs.append(Document(page_content=text, metadata=md))
    return docs


def build_llm(model: str):
    return ChatOllama(
        model=model,
        temperature=0,
        model_kwargs={"num_ctx": NUM_CTX},
    )


# ----------- Prompts -----------
MAP_TMPL = """You are extracting one core concept from a course chunk.

Return ONLY a single-line JSON object (no code fences, no extra text) with this exact shape:
{{"concept":"...", "rationale":"...", "keywords":["...", "...", "..."]}}

Rules:
- Be technical, concise (<= 120 tokens total).
- 1 concept max.
- 2–6 keywords, lowercase single tokens or short phrases.
- If the chunk is purely boilerplate or duplicates prior sections, you may set "concept"="" and "keywords"=[].

Chunk:
{text}
"""

REDUCE_TMPL = """You are merging many map outputs for one course.

Input is a JSON array of items like:
[{{"concept":"...", "rationale":"...", "keywords":["..."]}}, ...]

Task:
- Deduplicate concepts.
- Normalize near-synonyms to a single preferred term (choose the most general/recognizable).
- Keep a short, non-overlapping rationale per concept.
- Merge keywords per concept (dedupe, 2–8 total).

Return ONLY a compact JSON array with objects of this exact shape:
[{{"concept":"...", "rationale":"...", "keywords":["...", "..."]}}, ...]
NO code fences. NO commentary.
Items:
{text}
"""

# ------------------------------


def extract_first_json_object(s: str) -> Optional[Dict[str, Any]]:
    """
    Try to extract the first JSON object from a model string response.
    """
    if not s:
        return None

    # Trim code fences if present
    s2 = s.strip()
    s2 = re.sub(r"^```(?:json)?\s*|\s*```$", "", s2, flags=re.IGNORECASE)

    # Fast path: whole string is a JSON object
    try:
        data = json.loads(s2)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # Fallback: locate first {...} block
    m = re.search(r"\{.*\}", s2, flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def coerce_item(obj: Dict[str, Any], fallback: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """
    Validate/coerce a single mapped item to the required schema.
    If unusable, return None (it will be filtered out).
    """
    if not isinstance(obj, dict):
        return None

    concept = obj.get("concept")
    rationale = obj.get("rationale")
    keywords = obj.get("keywords")

    # If concept missing/empty, try to salvage from fallback context
    if not concept or not isinstance(concept, str):
        # Use lesson/submodule/module as best-effort concept guess
        concept = fallback.get("lesson") or fallback.get("submodule") or fallback.get("module")
        # If still nothing meaningful, drop this item
        if not concept or not concept.strip():
            return None

    concept = concept.strip()
    if not concept:
        return None

    # Rationale cleanup
    if not isinstance(rationale, str) or not rationale.strip():
        rationale = "Key idea extracted from course material."

    # Keywords cleanup
    if not isinstance(keywords, list):
        keywords = []
    # normalize list to strings and lowercase, drop empties
    kw_norm = []
    for k in keywords:
        if isinstance(k, str):
            k2 = k.strip().lower()
            if k2:
                kw_norm.append(k2)
    kw_norm = list(dict.fromkeys(kw_norm))[:8]  # dedupe and cap

    return {"concept": concept, "rationale": rationale.strip(), "keywords": kw_norm}


def map_one(llm, prompt: PromptTemplate, doc: Document) -> Optional[Dict[str, Any]]:
    txt = doc.page_content.strip()
    # Minor safety: avoid sending empty chunks
    if not txt:
        return None
    try:
        out = llm.invoke(prompt.format(text=txt))
        content = getattr(out, "content", out)  # LC messages vs plain
        obj = extract_first_json_object(str(content))
        item = coerce_item(obj or {}, {
            "module": doc.metadata.get("module") or "",
            "submodule": doc.metadata.get("submodule") or "",
            "lesson": doc.metadata.get("lesson") or "",
        })
        return item
    except Exception:
        # Print a compact error once per chunk
        print("[map error]", repr(traceback.format_exc().splitlines()[-1]))
        return None


def reduce_items(llm, prompt: PromptTemplate, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # If nothing mapped, return empty list early
    if not items:
        return []

    # Feed the raw items to reducer
    items_str = json.dumps(items, ensure_ascii=False)
    out = llm.invoke(prompt.format(text=items_str))
    content = getattr(out, "content", out)
    txt = str(content).strip()
    # Strip code fences if present
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE)

    # Parse array; if it fails, fall back to items as-is (dedup by concept)
    merged: List[Dict[str, Any]]
    try:
        data = json.loads(txt)
        if isinstance(data, list):
            merged = []
            seen = set()
            for obj in data:
                if not isinstance(obj, dict):
                    continue
                concept = (obj.get("concept") or "").strip()
                if not concept or concept.lower() in seen:
                    continue
                seen.add(concept.lower())
                rationale = (obj.get("rationale") or "").strip() or "Key idea extracted from course material."
                kws = obj.get("keywords") or []
                kws = [k.strip().lower() for k in kws if isinstance(k, str) and k.strip()]
                kws = list(dict.fromkeys(kws))[:8]
                merged.append({"concept": concept, "rationale": rationale, "keywords": kws})
            return merged
    except Exception:
        pass

    # Simple fallback: dedupe original items by concept
    dedup, seen = [], set()
    for it in items:
        c = it["concept"].strip().lower()
        if c in seen:
            continue
        seen.add(c)
        dedup.append(it)
    return dedup


def write_outputs(out_dir: Path, course_name: str, merged: List[Dict[str, Any]], write_min: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"reforge_context_{course_name}.json"
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")

    if write_min:
        # Minimal form: [{"concept": "...", "keywords": [...]}, ...]
        mini = [{"concept": it["concept"], "keywords": it.get("keywords", [])} for it in merged]
        out_min = out_dir / f"reforge_context_{course_name}_min.json"
        out_min.write_text(json.dumps(mini, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out_min}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course-dir", required=True, help="Path to a single course folder to summarize")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--limit-chunks", type=int, default=0, help="Process only first N chunks")
    ap.add_argument("--minify", action="store_true", help="Also write a _min.json companion file")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    print(f"Root: {ROOT}")

    course_dir = Path(args.course_dir)
    if not course_dir.is_absolute():
        course_dir = (ROOT / course_dir).resolve()
    if not course_dir.exists():
        print(f"Course dir not found: {course_dir}")
        return

    docs = load_docs(course_dir)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    if args.limit_chunks and args.limit_chunks > 0:
        chunks = chunks[: args.limit_chunks]
    print(f"Docs: {len(docs)} | Chunks: {len(chunks)}")

    if not chunks:
        print("No chunks to process.")
        return

    llm = build_llm(args.model)
    map_prompt = PromptTemplate(template=MAP_TMPL, input_variables=["text"])

    start = time.time()
    items: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futures = [ex.submit(map_one, llm, map_prompt, ch) for ch in chunks]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Mapping"):
            res = f.result()
            if isinstance(res, dict):
                items.append(res)

    dur = time.time() - start
    print(f"Map stage: {len(items)} items in {dur:.1f}s")

    if not items:
        print("No mapped items. Check that Ollama is running and the model is available (e.g., `ollama run mistral:7b-instruct \"ok?\"`).")
        return

    reduce_prompt = PromptTemplate(template=REDUCE_TMPL, input_variables=["text"])
    merged = reduce_items(llm, reduce_prompt, items)

    out_dir = ROOT / "0-Outputs"
    write_outputs(out_dir, course_dir.name, merged, write_min=args.minify)


if __name__ == "__main__":
    main()
