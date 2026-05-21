#!/usr/bin/env python3
import argparse, re, sys
from pathlib import Path

ILLEGAL = r'<>:"/\\|?*'
ILLEGAL_RE = re.compile(r'[{}]'.format(re.escape(ILLEGAL)))
WS_RE = re.compile(r'\s+')

def sanitize(name: str) -> str:
    name = name.strip().rstrip(".")
    name = name.replace(":", " - ").replace("—", "-").replace("–", "-").replace("’","'")
    name = ILLEGAL_RE.sub("-", name)
    name = WS_RE.sub(" ", name)
    return name[:180] if name else "untitled"

def indent_level(line: str) -> int:
    # tabs treated as 4 spaces
    s = line.expandtabs(4)
    nspaces = len(s) - len(s.lstrip(" "))
    return nspaces // 4, s.strip("\n")

def write_txt(path: Path, text: str, overwrite: bool, dry: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        return
    if not dry:
        path.write_text(text.rstrip() + "\n", encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to raw .txt")
    ap.add_argument("--discipline", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out-dir", default="courses")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--peek", action="store_true")
    args = ap.parse_args()

    raw = Path(args.input).read_text(encoding=args.encoding).splitlines()
    # strip BOM on first line if present
    if raw and raw[0].startswith("\ufeff"):
        raw[0] = raw[0].lstrip("\ufeff")

    # Expected levels:
    # L0: course, L1: module, L2: submodule, L3: lesson, L4+: body
    course = None
    modules = []
    submodules = []
    lessons = []
    bodies = []
    m_idx = s_idx = l_idx = 0

    current = {"course": None, "module": None, "submodule": None, "lesson": None}
    body_buf = []

    def flush_lesson():
        nonlocal body_buf
        if current["lesson"] is not None:
            text = "\n".join(body_buf).strip()
            lessons.append((m_idx, s_idx, l_idx, current["module"], current["submodule"], current["lesson"], text))
        body_buf = []

    for line in raw:
        lvl, content = indent_level(line)
        if not content.strip():
            if body_buf:
                body_buf.append("")  # preserve paragraph breaks
            continue

        if lvl == 0:
            flush_lesson()
            course = sanitize(content)
            current.update({"course": course, "module": None, "submodule": None, "lesson": None})
            m_idx = s_idx = l_idx = 0
        elif lvl == 1:  # module
            flush_lesson()
            m_idx += 1; s_idx = 0; l_idx = 0
            current.update({"module": sanitize(content), "submodule": None, "lesson": None})
        elif lvl == 2:  # submodule
            flush_lesson()
            s_idx += 1; l_idx = 0
            current.update({"submodule": sanitize(content), "lesson": None})
        elif lvl == 3:  # lesson
            flush_lesson()
            l_idx += 1
            current.update({"lesson": sanitize(content)})
        else:  # lvl >= 4 -> body
            # only collect body if we have a lesson context
            if current["lesson"] is not None:
                body_buf.append(content.strip())
            # if there is stray body without lesson, ignore (no fallback as requested)

    flush_lesson()

    root = Path(args.out_dir) / args.discipline / args.slug
    if args.peek:
        print(f"Root output dir: {root}\n")
        print("[OUTLINE]")
        print(f"{course or '??'}  (kind=course)")
        seen_m = {}
        seen_s = {}
        for m_i, s_i, l_i, m, s, l, txt in lessons:
            if m_i not in seen_m:
                print(f"  {m or '??'}  (kind=module)")
                seen_m[m_i] = True
                seen_s.clear()
            if s_i not in seen_s:
                print(f"    {s or '??'}  (kind=submodule)")
                seen_s[s_i] = True
            print(f"      {l or '??'}  (kind=lesson, content={len(txt)} chars)")
        # don't write in peek unless not dry-run explicitly
        # fall through to write if not peek? keep peek as view-only
        return

    # write files
    for m_i, s_i, l_i, m, s, l, txt in lessons:
        if not txt:
            continue  # skip empty lessons
        course_dir = root / course if course else root
        mod_dir = course_dir / f"{m_i:02d}-{m}"
        sub_dir = mod_dir / f"{s_i:02d}-{s}"
        fname = f"{l_i:02d}-{l}.txt"
        out_path = sub_dir / fname
        write_txt(out_path, txt, args.overwrite, args.dry_run)
        if args.dry_run:
            print("[dry-run]", out_path, f"({len(txt)} chars)")

if __name__ == "__main__":
    sys.exit(main())
