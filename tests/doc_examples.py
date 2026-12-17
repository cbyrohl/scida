"""Collect executable, top-level Markdown examples and run each page in isolation."""

import doctest
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
FENCE = re.compile(r"^(`{3,}|~{3,})(.*)$")
DIRECTIVE = re.compile(r"<!-- docs-test: (.+?) -->")


@dataclass
class Example:
    page: Path
    directive: str
    source: str

    @property
    def id(self):
        return " ".join(filter(None, [self.page.name, self.directive]))


def page_examples(page):
    lines = page.read_text(encoding="utf-8").splitlines(keepends=True)
    sources = {}
    annotations = {
        i for i, line in enumerate(lines) if line.startswith("<!-- docs-test:")
    }
    numbered = iter(enumerate(lines))
    for opening, line in numbered:
        match = FENCE.match(line)
        if not match:
            continue
        fence, info = match.groups()
        for closing, line in numbered:
            marker = line.rstrip()
            if len(marker) >= len(fence) and set(marker) == {fence[0]}:
                break
        else:
            raise ValueError(f"Unclosed fence at {page}:{opening + 1}")
        language = info.split()
        if not language or language[0] not in {"py", "python", "pycon"}:
            continue
        directive = ""
        if opening - 1 in annotations:
            annotations.remove(opening - 1)
            annotation = DIRECTIVE.fullmatch(lines[opening - 1].rstrip())
            if not annotation or not annotation[1].startswith(
                ("data ", "packages ", "manual ")
            ):
                raise ValueError(f"Invalid docs-test directive at {page}:{opening}")
            directive = annotation[1]
        source = sources.setdefault(directive, ["\n"] * len(lines))
        body = "".join(lines[opening + 1 : closing])
        if language[0] == "pycon":
            for prompt in doctest.DocTestParser().get_examples(body, name=str(page)):
                start = opening + 1 + prompt.lineno
                code = prompt.source.splitlines(keepends=True)
                source[start : start + len(code)] = code
        else:
            code = body.splitlines(keepends=True)
            source[opening + 1 : opening + 1 + len(code)] = code
    if annotations:
        raise ValueError(f"Orphan docs-test directive at {page}:{min(annotations) + 1}")
    return [
        Example(page, directive, "".join(code)) for directive, code in sources.items()
    ]


def examples(*, archive):
    return [
        example
        for page in sorted(DOCS.glob("*.md"))
        for example in page_examples(page)
        if example.directive.startswith("data ") == archive
    ]


def run_example(example, directory):
    # Keep logging, Dask callbacks, plotting backends and config local to this example.
    env = {k: v for k, v in os.environ.items() if not k.startswith("SCIDA_")}
    env.update(
        HOME=str(directory), MPLBACKEND="Agg", SCIDA_CACHE_PATH=str(directory / "cache")
    )
    env.pop("IS_TNGLAB", None)
    env.pop("NB_USER", None)
    config_dir = directory / ".config" / "scida"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yaml").write_text("datafolders: []\nnthreads: 1\n")
    runner = "import sys; exec(compile(sys.stdin.read(), sys.argv[1], 'exec'))"
    subprocess.run(
        [sys.executable, "-c", runner, str(example.page)],
        input=example.source,
        text=True,
        cwd=directory,
        env=env,
        check=True,
    )
