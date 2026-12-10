"""Download the NTREX-128 reference files used in the experiments (parallel news sentences)."""

from __future__ import annotations

import urllib.request

from mcs.common import DATA, LANGS

URL = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/newstest2019-ref.{code}.txt"


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for lang in LANGS.values():
        out = DATA / f"ntrex.{lang.code}.txt"
        if not out.exists():
            urllib.request.urlretrieve(URL.format(code=lang.code), out)
        print(out, sum(1 for _ in out.open(encoding="utf-8")), "lines")


if __name__ == "__main__":
    main()
