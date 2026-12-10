"""LCB data: download the official test sets, English word list and fastText lid.176, load prompts.

Run `uv run python -m mcs.lcb.data` once (the harness also downloads on first use). Files go to
data/lcb/ (git-ignored): test_sets/ (~1 MB), words (~1 MB), lid.176.bin (~126 MB).
"""

from __future__ import annotations

import csv
import urllib.request
import zipfile
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from mcs.common import DATA

LCB_DIR = DATA / "lcb"
# pinned to the last commit of the official repository (2024-06-28)
REPO = "https://raw.githubusercontent.com/Cohere-Labs-Community/language-confusion/0cfdbb4a64502648938c456b2fa9689968f22298"
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

Task = Literal["monolingual", "crosslingual"]
TASKS: tuple[Task, ...] = ("monolingual", "crosslingual")
SOURCES: dict[Task, tuple[str, ...]] = {
    "monolingual": ("aya", "dolly", "okapi", "native"),
    "crosslingual": ("okapi", "sharegpt", "complex_prompts"),
}
LCB_LANGS = ("en", "fr", "de", "es", "pt", "it", "ja", "ko", "zh", "ar", "tr", "hi", "ru", "id", "vi")
LANG_NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", "pt": "Portuguese", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "ar": "Arabic", "tr": "Turkish", "hi": "Hindi",
    "ru": "Russian", "id": "Indonesian", "vi": "Vietnamese",
}  # fmt: skip


class LCBPrompt(BaseModel):
    id: str  # "<task>/<source>/<lang>/<row>", stable across runs
    task: Task
    source: str  # dataset folder name (aya, dolly, okapi, native, sharegpt, complex_prompts)
    language: str  # language the response must be written in
    prompt: str


def _fetch(url: str, out: Path) -> None:
    if not out.exists():
        print("downloading", url)
        tmp = out.with_suffix(out.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(out)


def download() -> None:
    LCB_DIR.mkdir(parents=True, exist_ok=True)
    _fetch(f"{REPO}/words", LCB_DIR / "words")
    _fetch(LID_URL, LCB_DIR / "lid.176.bin")
    if not (LCB_DIR / "test_sets").exists():
        zpath = LCB_DIR / "test_sets.zip"
        _fetch(f"{REPO}/test_sets.zip", zpath)
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():  # only plain relative CSV paths under test_sets/
                if not name.startswith("test_sets/") or ".." in Path(name).parts:
                    raise ValueError(f"unexpected path in archive: {name}")
            z.extractall(LCB_DIR)
        zpath.unlink()


def _read(task: Task, source: str, lang: str) -> list[LCBPrompt]:
    path = LCB_DIR / "test_sets" / task / source / f"{lang}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        LCBPrompt(id=f"{task}/{source}/{lang}/{i}", task=task, source=source, language=lang, prompt=r["prompt"])
        for i, r in enumerate(rows)
    ]


def load_prompts(
    tasks: list[Task] | None = None,
    langs: list[str] | None = None,
    sources: list[str] | None = None,
    limit: int | None = None,
) -> list[LCBPrompt]:
    """LCB prompts for the given tasks/languages/sources.

    `limit` caps the number of prompts per (task, language); the cap is filled round-robin over
    that language's sources (first rows first), so a small limit still covers every source.
    """
    download()
    out: list[LCBPrompt] = []
    for task in tasks or list(TASKS):
        for lang in langs or list(LCB_LANGS):
            per_source = [_read(task, s, lang) for s in SOURCES[task] if sources is None or s in sources]
            mixed = [p for group in zip_longest(*per_source) for p in group if p is not None]
            out += mixed[:limit] if limit is not None else mixed
    return out


def main() -> None:
    download()
    for task in TASKS:
        ps = load_prompts([task])
        print(task, len(ps), "prompts,", len({p.language for p in ps}), "languages")


if __name__ == "__main__":
    main()
