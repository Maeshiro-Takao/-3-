"""全24場のレース・気象データを場別・前期後期で保存する。

レースデータの列:
  開催日,日目,レース,艇,着,登番,モーター,ボート,展示,3連単オッズ,グレード,
  距離,進入,スタートタイミング,レースタイム,決まり手
    進入〜決まり手と3連単オッズはレース後に決まる値。予測するレース自身の入力には使わない。
    スタートタイミング: 秒。フライングは負（F0.01 → -0.01） / レースタイム: 秒。記録なしは空欄
    決まり手: 1着艇の勝ち方。同じレースの全艇に同じ値が入る
気象データ:
  開催日,日目,レース,天気,風向,風速,波高

グレード（一般 / G3 / G2 / G1 / SG）:
  丸亀 2014年以降 … 元データ/丸亀グレード別レース2014_2025.csv
  徳山 2014年以降 … 元データ/徳山グレード別レース2014_2025 の節開始日
  その他・公式未収録 … 開催名からの推定（SG/G1/G2/G3キーワード）

使い方:
    python レースデータ抽出コード/ExtractAllVenuesRD.py
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ExtRD import (  # noqa: E402
    BLOCK_DATE,
    KBGN_RE,
    KEND_RE,
    RACE_INPUT_DIR,
    extract_date_from_filename,
    extract_meeting_title,
    file_sort_key,
    process_marugame_block,
)

BASE = next(p for p in Path(__file__).resolve().parents if (p / "元データ").is_dir())
RACE_DIR = BASE / "レースデータ"
WEATHER_DIR = BASE / "気象データ"
MARUGAME_GRADE = BASE / "元データ" / "丸亀グレード別レース2014_2025.csv"
TOKUYAMA_GRADE_DIR = BASE / "元データ" / "徳山グレード別レース2014_2025"
YEARS = range(12, 26)  # 2012-2025
KEY = ["開催日", "日目", "レース"]
GRADE_VALUES = ("一般", "G3", "G2", "G1", "SG")
RACE_COLS = KEY + ["艇", "着", "登番", "モーター", "ボート", "展示", "3連単オッズ", "グレード",
                    "距離", "進入", "スタートタイミング", "レースタイム", "決まり手"]
WEATHER_COLS = KEY + ["天気", "風向", "風速", "波高"]

VENUE_NAMES = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島", "05": "多摩川",
    "06": "浜名湖", "07": "蒲郡", "08": "常滑", "09": "津", "10": "三国",
    "11": "びわこ", "12": "住之江", "13": "尼崎", "14": "鳴門", "15": "丸亀",
    "16": "児島", "17": "宮島", "18": "徳山", "19": "下関", "20": "若松",
    "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村",
}

SG_KW = [
    "グランドチャンピオン", "オーシャンカップ", "オーシャンC", "モーターボート記念",
    "ボートレースメモリアル", "全日本選手権", "ボートレースダービー", "賞金王",
    "笹川賞", "ボートレースオールスター", "総理大臣杯", "ボートレースクラシック",
    "ボートレースグランプリ", "グランプリシリーズ",
]
G1_KW = [
    "地区選手権", "名人戦", "マスターズチャンピオン", "ヤングダービー",
    "レディースチャンピオン", "クイーンズクライマックス", "新鋭王座", "女子王座",
]
G2_KW = ["モーターボート大賞", "全国ボートレース甲子園", "秩父宮妃記念"]
G3_KW = ["企業杯", "オールレディース", "レディースカップ", "マスターズリーグ"]
ANNIV_EXCLUDE = re.compile(r"ボートピア|チケットショップ|ＢＰ|BTS|ＢＴＳ|創刊|発刊")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def infer_grade(title: str | None) -> str:
    if not title:
        return "一般"
    t = _norm(title)
    if re.search(r"SG|ＳＧ", t):
        return "SG"
    for kw in SG_KW:
        if _norm(kw) in t:
            return "SG"
    if re.search(r"(?<![0-9])G1|Ｇ１", t):
        return "G1"
    if re.search(r"開設\d+周年", t) and not ANNIV_EXCLUDE.search(t):
        return "G1"
    for kw in G1_KW:
        if _norm(kw) in t:
            return "G1"
    if re.search(r"(?<![0-9])G2|Ｇ２", t):
        return "G2"
    for kw in G2_KW:
        if _norm(kw) in t:
            return "G2"
    if re.search(r"(?<![0-9])G3|Ｇ３", t):
        return "G3"
    for kw in G3_KW:
        if _norm(kw) in t:
            return "G3"
    return "一般"


def normalize_grade(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "一般"
    text = unicodedata.normalize("NFKC", str(value).strip())
    text = text.replace("Ｇ", "G").replace(" ", "")
    key = text.upper()
    if key in {"SG"}:
        return "SG"
    if key in {"G1", "GI", "GⅠ"}:
        return "G1"
    if key in {"G2", "GII", "GⅡ"}:
        return "G2"
    if key in {"G3", "GIII", "GⅢ"}:
        return "G3"
    if text in {"一般", "一般戦"}:
        return "一般"
    return text if text in GRADE_VALUES else "一般"


def load_marugame_grades() -> pd.DataFrame:
    g = pd.read_csv(MARUGAME_GRADE, usecols=KEY + ["グレード"])
    g["開催日"] = g["開催日"].astype(str)
    g["グレード"] = g["グレード"].map(normalize_grade)
    return g.drop_duplicates(KEY, keep="last")


def load_tokuyama_meet_grades() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for path in sorted(TOKUYAMA_GRADE_DIR.glob("*/*_ALL.csv")):
        d = pd.read_csv(path)
        need = {"year", "month", "start_day", "grade"}
        if not need.issubset(d.columns):
            continue
        d["開催初日"] = pd.to_datetime(
            {
                "year": pd.to_numeric(d["year"], errors="coerce"),
                "month": pd.to_numeric(d["month"], errors="coerce"),
                "day": pd.to_numeric(d["start_day"], errors="coerce"),
            },
            errors="coerce",
        ).dt.strftime("%Y-%m-%d")
        d["グレード"] = d["grade"].map(normalize_grade)
        parts.append(d[["開催初日", "グレード"]].dropna(subset=["開催初日"]))
    if not parts:
        return pd.DataFrame(columns=["開催初日", "グレード"])
    return pd.concat(parts, ignore_index=True).drop_duplicates("開催初日", keep="last")


def extract_all() -> pd.DataFrame:
    records: list[dict] = []
    for year in YEARS:
        year_dir = RACE_INPUT_DIR / f"{year}年"
        if not year_dir.exists():
            print(f"  スキップ: {year_dir}")
            continue
        print(f"  抽出中 {year + 2000}年...")
        for txt_file in sorted(year_dir.rglob("*.TXT"), key=file_sort_key):
            fallback = extract_date_from_filename(txt_file.name)
            with open(txt_file, encoding="UTF-8") as f:
                lines = f.readlines()

            in_block = False
            venue: str | None = None
            block: list[str] = []
            for raw in lines:
                s = raw.strip()
                m_bgn = KBGN_RE.match(s)
                if m_bgn:
                    if in_block and block and venue in VENUE_NAMES:
                        records.extend(_flush(block, fallback, venue))
                    venue = m_bgn.group(1)
                    in_block = True
                    block = []
                    continue
                if KEND_RE.match(s):
                    if in_block and block and venue in VENUE_NAMES:
                        records.extend(_flush(block, fallback, venue))
                    in_block = False
                    venue = None
                    block = []
                    continue
                if in_block:
                    block.append(s)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def _flush(block: list[str], fallback: str | None, venue: str) -> list[dict]:
    rows = process_marugame_block(block, fallback)
    if not rows:
        return []
    title = extract_meeting_title(block)
    grade = infer_grade(title)
    opening = None
    m = None
    for line in block:
        m = BLOCK_DATE.search(line)
        if m:
            opening = f"{int(m.group(2)):04d}-{int(m.group(3)):02d}-{int(m.group(4)):02d}"
            # opening of the *day*, not the meet. meet opening = 開催日 - 日目 + 1
            break
    out = []
    for row in rows:
        rec = row.copy()
        rec["場コード"] = venue
        rec["場"] = VENUE_NAMES[venue]
        rec["レース名"] = title or ""
        rec["グレード推定"] = grade
        rec["開催初日"] = (
            (
                pd.Timestamp(rec["開催日"]) - pd.Timedelta(days=int(rec["日目"]) - 1)
            ).strftime("%Y-%m-%d")
            if rec.get("開催日") and rec.get("日目")
            else opening
        )
        out.append(rec)
    return out


def assign_grade(df: pd.DataFrame) -> pd.DataFrame:
    """公式CSVがあればそれを優先し、なければ開催名推定を使う。"""
    out = df.copy()
    out["開催日"] = out["開催日"].astype(str)
    out["グレード"] = out["グレード推定"].map(normalize_grade)

    mg = out["場コード"] == "15"
    if mg.any() and MARUGAME_GRADE.exists():
        official = load_marugame_grades()
        merged = out.loc[mg, KEY].merge(official, on=KEY, how="left")
        has = merged["グレード"].notna().to_numpy()
        idx = out.index[mg]
        out.loc[idx[has], "グレード"] = merged.loc[has, "グレード"].to_numpy()

    tk = out["場コード"] == "18"
    tok = load_tokuyama_meet_grades()
    if tk.any() and len(tok) and "開催初日" in out.columns:
        merged = out.loc[tk, ["開催初日"]].merge(tok, on="開催初日", how="left")
        has = merged["グレード"].notna().to_numpy()
        idx = out.index[tk]
        out.loc[idx[has], "グレード"] = merged.loc[has, "グレード"].to_numpy()

    out["グレード"] = out["グレード"].map(normalize_grade)
    return out


def save_split(df: pd.DataFrame) -> None:
    RACE_DIR.mkdir(parents=True, exist_ok=True)
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    df["開催日"] = pd.to_datetime(df["開催日"])
    df["進入"] = df["進入"].astype("Int64")
    df["_年"] = df["開催日"].dt.year
    df["_期"] = np_where_term(df["開催日"].dt.month)

    summary = []
    for (venue, year, term), g in df.groupby(["場", "_年", "_期"], sort=True):
        race = g[RACE_COLS].sort_values(KEY + ["艇"])
        weather = (
            g[WEATHER_COLS]
            .drop_duplicates(KEY)
            .sort_values(KEY)
        )
        race_path = RACE_DIR / f"{venue}_{int(year)}_{term}_レースデータ.csv"
        weather_path = WEATHER_DIR / f"{venue}_{int(year)}_{term}_気象データ.csv"
        race.to_csv(race_path, index=False, encoding="UTF-8-sig")
        weather.to_csv(weather_path, index=False, encoding="UTF-8-sig")
        n_race = g.drop_duplicates(KEY).shape[0]
        summary.append((venue, int(year), term, n_race, len(race)))
        print(f"  {venue} {year} {term}: {n_race}レース / {len(race)}行")

    pd.DataFrame(summary, columns=["場", "年", "期", "レース数", "行数"]).to_csv(
        RACE_DIR / "_全場サマリ.csv", index=False, encoding="UTF-8-sig"
    )
    races = df.drop_duplicates(["場"] + KEY)
    grade_summary = (
        races.groupby(["場", "グレード"], sort=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(GRADE_VALUES), fill_value=0)
        .reset_index()
    )
    grade_summary.to_csv(
        RACE_DIR / "_全場グレード内訳.csv", index=False, encoding="UTF-8-sig"
    )


def np_where_term(months: pd.Series) -> pd.Series:
    return months.map(lambda m: "前期" if m <= 6 else "後期")


def main() -> None:
    print("全場の競走成績を抽出...")
    raw = extract_all()
    print(f"抽出行: {len(raw):,}")
    print("グレードを付与...")
    tagged = assign_grade(raw)
    races = tagged.drop_duplicates(["場"] + KEY)
    print(f"レース数: {len(races):,} / 場数: {tagged['場'].nunique()}")
    print("グレード内訳:", races["グレード"].value_counts().to_dict())
    print("場別・前期後期で保存...")
    save_split(tagged)
    print("完了")


if __name__ == "__main__":
    main()
