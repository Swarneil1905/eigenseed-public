"""Build one static page for GitHub Pages and Hugging Face Spaces."""
from base64 import b64encode
from html import escape
from build import FILES, HERE, source


def build():
    page = source("index.html")
    js = (source("web.js").replace("__TOKENIZER__", FILES["bpe"][1])
          .replace("__WEIGHTS__", FILES["weights"][1]))
    notices = "\n\n".join(source("../" + path) for path in (
        "NOTICES.md", "LICENSE", "UPSTREAM-MIT.txt", "runtime/UNICODE-LICENSE.txt"))
    parts = {
        "connect-src 'none'": "connect-src https://huggingface.co https://*.hf.co https://*.huggingface.co",
        "<title>Story Studio · Eigenseed</title>": """<meta name="referrer" content="no-referrer">
<meta name="description" content="Start a story and watch a 29.5M parameter language model continue it on your CPU. Your story stays in your browser.">
<title>Eigenseed Story Studio · Write with Story 30M</title>""",
        " Local only</span>": """ On your device</span>
  <a href="https://swarneil1905.github.io/eigenseed-public/research/story-30m/" target="_blank" rel="noopener noreferrer">Research</a>
  <a href="#learn" id="explain">How it works</a>
  <a href="https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-Story-Studio-v0.2.0.zip" target="_blank" rel="noopener noreferrer">Offline ZIP</a>""",
        'id="help"': 'id="help" aria-label="Studio help"',
        "Write an opening and let Eigenseed continue the story.": "Start a story. Story 30M writes what comes next.",
        "D65-W · Story": "Story 30M",
        "Checking files…": "Runs on your CPU",
        '<button id="starter">': """<progress id="progress" hidden max="1" aria-label="Loading model"></progress>
        <p id="downloadNote">First use downloads 118 MB. Your text stays in this browser.</p>
        <button id="starter">""",
        "This page runs locally and sends no requests. It keeps no story history. Close the tab to unload the model.":
            "On first use, this page downloads the public model and tokenizer from Hugging Face and verifies their checksums. Your browser may cache them. Story Studio never uploads your opening or continuation. The hosting site can log page and file requests. For fully offline use, download the ZIP.",
        "Open the extracted HTML in a desktop browser with JavaScript enabled.": "Enable JavaScript to run Story Studio.",
        "</main>": source("web-footer.html").replace("__NOTICES__", escape(notices)) + "</main>",
        "__CSS__": source("studio.css") + source("web.css"),
        "__DATA__": "",
        "__ENGINE__": source("engine.js"),
        "__UI__": js + "\n" + source("ui.js").replace("/*UNICODE_TABLE*/", source("../runtime/categories.inc").split("\n", 1)[1]),
    }
    for old, new in parts.items():
        if old not in page:
            raise ValueError(old)
        page = page.replace(old, new)
    for name in ("seed.svg", "hills.svg"):
        data = b64encode((HERE / name).read_bytes()).decode("ascii")
        page = page.replace("/" + name, "data:image/svg+xml;base64," + data)
    return page


if __name__ == "__main__":
    output = HERE.parent / "docs"
    output.mkdir(exist_ok=True)
    (output / "index.html").write_text(build(), encoding="utf-8")
