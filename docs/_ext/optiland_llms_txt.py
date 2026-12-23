"""Sphinx extension: write ``llms.txt`` and ``llms-full.txt`` for AI assistants.

`llms.txt <https://llmstxt.org>`_ is a plain-text index that tells language
models and AI coding assistants what a site contains and where. After every
HTML build this extension writes two files to the output root:

* ``llms.txt``: a short description of Optiland and a Markdown list of every
  page, grouped by section, with absolute URLs under ``html_baseurl``. The
  API reference and the developer guide go under ``## Optional``, the
  section the format reserves for material a reader can skip.
* ``llms-full.txt``: the text of the guides, tutorials and gallery examples
  in one file, so an assistant can load the user documentation in a single
  request. reStructuredText pages are included as written; notebooks
  contribute their Markdown and code cells, without outputs. API pages are
  left out because their source is only ``autodoc`` directives.

Both files are generated from the documents Sphinx found in this build, so
new pages appear without editing this extension.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sphinx.application import Sphinx

SUMMARY = (
    "Optiland is an open-source Python library for optical design and "
    "analysis: sequential and non-sequential ray tracing, first-order and "
    "aberration analysis, wavefront, PSF and MTF, optimization and "
    "tolerancing, on NumPy or differentiable PyTorch backends."
)

INTRO = """\
Lengths are in mm, wavelengths in µm, field angles in degrees and surface
tilts in radians. A lens is an `Optic`: an ordered list of surfaces where
surface 0 is the object and the last surface is the image, and a surface's
`thickness` and `material` describe the space after it.

An agent skill for AI coding assistants is maintained in the source
repository under `skills/optiland/`:
https://github.com/optiland/optiland/tree/master/skills/optiland
"""

# (section title, docname prefix); first match wins. "" matches the rest.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("Tutorials", "examples/"),
    ("Examples gallery", "gallery/"),
    ("API reference", "api/"),
    ("Developer guide", "developers_guide/"),
    ("Guides", ""),
)
OPTIONAL_SECTIONS = frozenset({"API reference", "Developer guide"})
FULL_TEXT_SECTIONS = ("Guides", "Tutorials", "Examples gallery")
SECTION_ORDER = ("Guides", "Tutorials", "Examples gallery")

# Pages that are navigation or build artifacts, not content.
SKIPPED_DOCS = frozenset({"404", "genindex", "search", "sg_execution_times"})
SKIPPED_PREFIXES = ("auto_examples/", "references/")

_DATA_URI = re.compile(r"data:image/[a-zA-Z+.-]+;base64,[A-Za-z0-9+/=\s]+")


def _section_of(docname: str) -> str:
    for title, prefix in SECTIONS:
        if docname.startswith(prefix):
            return title
    raise AssertionError("SECTIONS must end with a catch-all entry")


def _notebook_text(path: Path) -> str:
    """Return the Markdown and code cells of a notebook, without outputs."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    parts = []
    for cell in notebook.get("cells", []):
        source = "".join(cell.get("source", [])).strip()
        if not source:
            continue
        if cell.get("cell_type") == "markdown":
            parts.append(source)
        elif cell.get("cell_type") == "code":
            parts.append(f"```python\n{source}\n```")
    return "\n\n".join(parts)


def _page_text(path: Path) -> str:
    if path.suffix == ".ipynb":
        text = _notebook_text(path)
    else:
        text = path.read_text(encoding="utf-8")
    return _DATA_URI.sub("data:image/omitted", text).strip()


def _collect(app: Sphinx) -> dict[str, list[tuple[str, str, str]]]:
    """Group the documents of this build by section.

    Returns:
        Section title to a list of ``(docname, title, url)``, sorted by
        docname.
    """
    env = app.builder.env
    base_url = app.config.html_baseurl
    sections: dict[str, list[tuple[str, str, str]]] = {}
    root = app.config.root_doc
    for docname in sorted(env.found_docs, key=lambda d: (d != root, d)):
        if docname in SKIPPED_DOCS or docname.startswith(SKIPPED_PREFIXES):
            continue
        title_node = env.titles.get(docname)
        title = title_node.astext().strip() if title_node else docname
        url = base_url + app.builder.get_target_uri(docname)
        sections.setdefault(_section_of(docname), []).append((docname, title, url))
    return sections


def _ordered(sections: dict[str, list]) -> list[str]:
    rest = sorted(name for name in sections if name not in SECTION_ORDER)
    return [name for name in SECTION_ORDER if name in sections] + rest


def _llms_txt(app: Sphinx, sections: dict[str, list[tuple[str, str, str]]]) -> str:
    lines = [f"# {app.config.project}", "", f"> {SUMMARY}", "", INTRO]
    lines.append(
        f"The full text of the guides, tutorials and examples is in one file: "
        f"{app.config.html_baseurl}llms-full.txt"
    )
    lines.append("")
    required = [s for s in _ordered(sections) if s not in OPTIONAL_SECTIONS]
    optional = [s for s in _ordered(sections) if s in OPTIONAL_SECTIONS]
    for section in required:
        lines += [f"## {section}", ""]
        lines += [f"- [{title}]({url})" for _, title, url in sections[section]]
        lines.append("")
    if optional:
        lines += ["## Optional", ""]
        for section in optional:
            lines += [
                f"- [{section}: {title}]({url})" for _, title, url in sections[section]
            ]
        lines.append("")
    return "\n".join(lines)


def _llms_full_txt(app: Sphinx, sections: dict[str, list[tuple[str, str, str]]]) -> str:
    env = app.builder.env
    parts = [f"# {app.config.project}\n\n> {SUMMARY}\n\n{INTRO}"]
    for section in FULL_TEXT_SECTIONS:
        for docname, title, url in sections.get(section, []):
            source = Path(env.doc2path(docname))
            parts.append(
                f"{'=' * 79}\n# {title}\n\nSource: {url}\n\n{_page_text(source)}"
            )
    return "\n\n".join(parts) + "\n"


def write_llms_txt(app: Sphinx, exception: Exception | None) -> None:
    """Write ``llms.txt`` and ``llms-full.txt`` after a successful HTML build.

    Args:
        app: The Sphinx application.
        exception: The exception that ended the build, if any.
    """
    if exception is not None or app.builder.name not in {"html", "dirhtml"}:
        return
    sections = _collect(app)
    outdir = Path(app.outdir)
    (outdir / "llms.txt").write_text(_llms_txt(app, sections), encoding="utf-8")
    (outdir / "llms-full.txt").write_text(
        _llms_full_txt(app, sections), encoding="utf-8"
    )


def setup(app: Sphinx) -> dict[str, object]:
    """Register the extension with Sphinx.

    Args:
        app: The Sphinx application.

    Returns:
        Extension metadata.
    """
    app.connect("build-finished", write_llms_txt)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
