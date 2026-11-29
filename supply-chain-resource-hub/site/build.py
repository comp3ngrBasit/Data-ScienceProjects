"""Build the searchable web directory (site/index.html) from README.md.

Usage:  python site/build.py
"""
import json
import re
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"Contents", "Contribute", "License"}
ITEM = re.compile(r"^- \[(?P<name>[^\]]+)\]\((?P<url>[^)]+)\)\s*$")


def kind_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if "github.com" in host:
        return "Open source"
    if "wikipedia.org" in host:
        return "Concept"
    if "amazon." in host:
        return "Book"
    if "kaggle.com" in host:
        return "Dataset"
    return "Website"


def parse(readme: str):
    section = sub = None
    items = []
    for line in readme.splitlines():
        if line.startswith("## "):
            section, sub = line[3:].strip(), None
        elif line.startswith("### "):
            sub = line[4:].strip()
        else:
            m = ITEM.match(line.strip())
            if m and section and section not in SKIP:
                url = m["url"]
                items.append({
                    "name": m["name"],
                    "url": url,
                    "section": section,
                    "sub": sub,
                    "kind": kind_of(url),
                    "host": urlparse(url).netloc.replace("www.", ""),
                    "repo": "/".join(urlparse(url).path.strip("/").split("/")[:2]) if "github.com" in url else None,
                })
    return items


def main():
    items = parse((ROOT / "README.md").read_text(encoding="utf-8"))
    template = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/[]", json.dumps(items, ensure_ascii=False))
    (ROOT / "site" / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote site/index.html with {len(items)} resources in {len({i['section'] for i in items})} sections")


if __name__ == "__main__":
    main()
