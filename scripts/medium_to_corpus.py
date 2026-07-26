import argparse
import html
import re
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree


TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def clean_html(raw: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</p\s*>", "\n\n", text)
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def read_medium_rss(username: str) -> list[tuple[str, str]]:
    url = f"https://medium.com/feed/@{username.lstrip('@')}"
    req = Request(url, headers={"User-Agent": "nanoGPT-plus corpus builder"})
    with urlopen(req, timeout=30) as response:
        xml_text = response.read()
    root = ElementTree.fromstring(xml_text)
    ns = {"content": "http://purl.org/rss/1.0/modules/content/"}
    posts = []
    for item in root.findall("./channel/item"):
        title = item.findtext("title") or "Untitled"
        content = item.findtext("content:encoded", namespaces=ns) or item.findtext("description") or ""
        body = clean_html(content)
        if body:
            posts.append((title.strip(), body))
    return posts


def iter_export_html(paths: list[Path]):
    for path in paths:
        if path.is_dir():
            yield from path.rglob("*.html")
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                for name in zf.namelist():
                    if name.lower().endswith(".html"):
                        yield path, name
        elif path.suffix.lower() in {".html", ".htm"}:
            yield path


def read_export(paths: list[Path]) -> list[tuple[str, str]]:
    posts = []
    for entry in iter_export_html(paths):
        if isinstance(entry, tuple):
            archive, name = entry
            with zipfile.ZipFile(archive) as zf:
                raw = zf.read(name).decode("utf-8", errors="ignore")
            title = Path(name).stem
        else:
            raw = entry.read_text(encoding="utf-8", errors="ignore")
            title = entry.stem
        body = clean_html(raw)
        if body:
            posts.append((title, body))
    return posts


def write_corpus(posts: list[tuple[str, str]], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for title, body in posts:
            f.write(f"# {title}\n\n{body}\n\n")
            f.write("=" * 80)
            f.write("\n\n")


def main():
    parser = argparse.ArgumentParser(description="Build data/corpus.txt from Medium RSS or Medium export HTML.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--username", help="Medium username, e.g. anviwadhwa7")
    source.add_argument("--export", nargs="+", type=Path, help="Medium export zip, folder, or HTML files")
    parser.add_argument("--out", type=Path, default=Path("data/corpus.txt"))
    args = parser.parse_args()

    if args.username:
        posts = read_medium_rss(args.username)
    else:
        posts = read_export(args.export)

    write_corpus(posts, args.out)
    total_chars = sum(len(body) for _, body in posts)
    print({"posts": len(posts), "characters": total_chars, "out": str(args.out)})


if __name__ == "__main__":
    main()
