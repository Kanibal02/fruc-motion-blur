"""Shows the project's .md files in the browser the way GitHub does, from this computer only.

    python tools/docs-preview.py                    opens the README; Ctrl+C ends it
    python tools/docs-preview.py --run APP [FILES]  starts APP with its "More photos and details"
                                                    buttons leading here; ends with the app

Nothing leaves the computer: the server listens on 127.0.0.1 only. A page reloads by itself when
its file or a picture changes. Needs `pip install markdown-it-py`.
"""

import argparse
import html
import os
import re
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
PORT = 8765
OPTIONS = "fruc-motion-blur-rs/docs/options/README.md"
PAGES = [("README", "README.md"), ("What the options do", OPTIONS)]
TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
         ".svg": "image/svg+xml", ".webp": "image/webp", ".mp4": "video/mp4"}

STYLE = """
:root { color-scheme: light dark; --bg:#fff; --fg:#1f2328; --muted:#59636e; --line:#d1d9e0;
  --soft:#f6f8fa; --link:#0969da; --code:#818b981f; --bar:#f6f8fa; --note:#0969da; --tip:#1a7f37; --warn:#9a6700 }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#f0f6fc; --muted:#9198a1;
  --line:#3d444d; --soft:#151b23; --link:#4493f8; --code:#656c7633; --bar:#010409; --note:#4493f8; --tip:#3fb950; --warn:#d29922 } }
* { box-sizing:border-box } html { scroll-padding-top:64px }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.5 -apple-system,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif }
nav { position:sticky; top:0; z-index:2; display:flex; gap:4px; align-items:center; padding:8px 24px; background:var(--bar); border-bottom:1px solid var(--line); font-size:14px }
nav a { padding:6px 12px; border-radius:6px; color:var(--fg); text-decoration:none } nav a:hover { background:var(--code) }
nav a.on { font-weight:600; background:var(--code) } nav span { margin-left:auto; color:var(--muted) }
main { max-width:1012px; margin:24px auto 96px; padding:32px; border:1px solid var(--line); border-radius:6px }
h1,h2,h3,h4 { margin:24px 0 16px; line-height:1.25; font-weight:600 } h1 { font-size:2em } h2 { font-size:1.5em }
h1,h2 { padding-bottom:.3em; border-bottom:1px solid var(--line) } h3 { font-size:1.25em }
main > :first-child { margin-top:0 } p,ul,ol,table,blockquote,pre,details { margin:0 0 16px } ul,ol { padding-left:2em } li+li { margin-top:.25em }
a { color:var(--link) } img { max-width:100%; vertical-align:middle } hr { height:4px; border:0; background:var(--line); margin:24px 0 }
table { display:block; width:max-content; max-width:100%; overflow:auto; border-collapse:collapse }
th,td { padding:6px 13px; border:1px solid var(--line) } tr:nth-child(2n) td { background:var(--soft) }
code { padding:.2em .4em; font:85%/1.45 ui-monospace,Consolas,monospace; background:var(--code); border-radius:6px }
pre { padding:16px; overflow:auto; background:var(--soft); border-radius:6px } pre code { padding:0; background:none }
blockquote { padding:0 1em; color:var(--muted); border-left:.25em solid var(--line) } blockquote > :last-child { margin-bottom:0 }
.alert { padding:8px 16px; border-left:.25em solid var(--c); color:var(--fg) } .alert b.t { display:block; margin-bottom:4px; color:var(--c); font-weight:500 }
summary { cursor:pointer; font-weight:600 } details { padding:0 } :target { scroll-margin-top:64px } kbd { padding:3px 5px; border:1px solid var(--line); border-radius:6px; font:11px ui-monospace,Consolas,monospace; background:var(--soft) }
"""

RELOAD = """
let last; setInterval(async () => { try {
  const v = await (await fetch('/.changed?' + new URLSearchParams({p: location.pathname}))).text();
  if (last && v !== last) location.reload(); last = v; } catch {} }, 1000);
"""


def anchor(text: str, seen: dict) -> str:
    """The id GitHub gives a heading."""
    slug = re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")
    n = seen.get(slug, 0)
    seen[slug] = n + 1
    return f"{slug}-{n}" if n else slug


def plain(token) -> str:
    return "".join(t.content for t in token.children or [] if t.type in ("text", "code_inline"))


ALERT = re.compile(r"<blockquote>\s*<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*?)</blockquote>", re.S)
COLOURS = {"NOTE": "note", "TIP": "tip", "IMPORTANT": "note", "WARNING": "warn", "CAUTION": "warn"}


def render(file: Path) -> str:
    md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    tokens = md.parse(file.read_text(encoding="utf-8"))
    seen: dict = {}
    title = file.stem
    for i, t in enumerate(tokens):
        if t.type == "heading_open":
            text = plain(tokens[i + 1])
            t.attrSet("id", anchor(text, seen))
            if t.tag == "h1":
                title = text
    body = md.renderer.render(tokens, md.options, {})
    body = ALERT.sub(lambda m: f'<div class="alert" style="--c:var(--{COLOURS[m[1]]})">'
                               f'<b class="t">{m[1].capitalize()}</b><p>{m[2]}</div>', body)
    here = file.relative_to(ROOT).as_posix()
    tabs = "".join(f'<a href="/{quote(p)}"{" class=on" if p == here else ""}>{html.escape(n)}</a>'
                   for n, p in PAGES if (ROOT / p).is_file())
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{html.escape(title)}</title><style>{STYLE}</style>"
            f"<nav>{tabs}<span>preview on this PC</span></nav><main>{body}</main><script>{RELOAD}</script></html>")


def local(path: str) -> Path | None:
    """The file in the project that a URL path means; nothing outside of it, nothing hidden."""
    file = (ROOT / unquote(path).lstrip("/")).resolve()
    if not file.is_relative_to(ROOT) or any(p.startswith(".") for p in file.relative_to(ROOT).parts):
        return None
    if file.is_dir():
        file = file / "README.md"
    shown = file.suffix.lower() in TYPES or file.suffix == ".md" or file.name == "LICENSE"
    return file if file.is_file() and shown else None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        # (a page on the internet must not be able to read this through a name of its own)
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self.answer(403, "text/plain", b"")
        url = urlsplit(self.path)
        if url.path == "/.changed":
            file = local(url.query.removeprefix("p=").replace("%2F", "/")) or ROOT / "README.md"
            files = [file, *file.parent.glob("*.[jp][pn]g"), *(file.parent / "docs/images").glob("*")]
            return self.answer(200, "text/plain", str(max(f.stat().st_mtime for f in files if f.exists())).encode())
        file = local(url.path)
        if file is None:
            return self.answer(404, "text/plain; charset=utf-8", "There is no such page here.".encode())
        if file.suffix == ".md":
            return self.answer(200, "text/html; charset=utf-8", render(file).encode())
        self.answer(200, TYPES.get(file.suffix.lower(), "text/plain; charset=utf-8"), file.read_bytes())

    def answer(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_) -> None:
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # (on Windows this would let two servers share the port)
    allow_reuse_address = False


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--run", nargs=argparse.REMAINDER, help="an app and its arguments")
    run = a.parse_args().run
    for port in range(PORT, PORT + 20):
        try:
            server = Server(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit("no free port")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/"
    if run:
        subprocess.run(run, env=os.environ | {"FMB_OPTIONS_PAGE": base + OPTIONS}, check=False)
        return
    print(f"{base}  (Ctrl+C or closing this window ends it)")
    webbrowser.open(base)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
