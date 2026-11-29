"""Build the portfolio site (index.html at the project root) from projects.json and the code files.

Usage:  python site/build.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINES = 160  # long scripts are shown truncated; the full file is linked


def main():
    projects = json.loads((ROOT / "site" / "projects.json").read_text(encoding="utf-8"))
    for p in projects:
        code = p.get("code")
        if code:
            text = (ROOT / code).read_text(encoding="utf-8", errors="replace")
            if code.endswith(".ipynb"):  # show the notebook's code cells
                cells = json.loads(text)["cells"]
                text = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            lines = text.splitlines()
            p["codeText"] = "\n".join(lines[:MAX_LINES])
            p["codeLines"] = len(lines)
    html = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__PROJECTS__*/[]", json.dumps(projects, ensure_ascii=False).replace("</", "<\\/"))
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    print(f"index.html: {len(projects)} projects")


if __name__ == "__main__":
    main()
