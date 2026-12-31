"""競走成績TXTの空白を全年で統一する。

  全角空白・タブ・連続する空白 → 半角空白1つ、行頭・行末の空白 → 削除、改行 → LF
空白以外の文字は変えない。統一済みのファイルには触らないので、何度実行してもよい。

使い方:
    python NormalizeKS.py            # 整形する
    python NormalizeKS.py --check    # 整形が必要なファイルを数えるだけ
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = next(p for p in Path(__file__).resolve().parents if (p / "元データ").is_dir())
RACE_INPUT_DIR = BASE / "元データ" / "競走成績"


def normalize(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.replace("\r\n", "\n").split("\n"))


def main() -> None:
    check = "--check" in sys.argv[1:]
    for year_dir in sorted(RACE_INPUT_DIR.glob("*年")):
        files = sorted(year_dir.rglob("*.TXT"))
        changed = 0
        for path in files:
            before = path.read_bytes().decode("utf-8")
            after = normalize(before)
            if after == before:
                continue
            if before.split() != after.split():
                raise ValueError(f"空白以外が変わるため中止: {path}")
            changed += 1
            if not check:
                path.write_bytes(after.encode("utf-8"))
        print(f"{year_dir.name}: {len(files)}ファイル中 {changed}ファイル{'が要整形' if check else 'を整形'}")


if __name__ == "__main__":
    main()
