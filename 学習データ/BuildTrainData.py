"""元データのテキストから、学習用データを3種類のCSVで作る。

学習データ/競争成績データ/{レース場ID}.csv … 1行 = 1艇（元データ/競走成績 から）
    レースID, レース場ID, 開催日, レース数, 着順, 艇番, 選手登録番号, 選手名,
    モーター番号, ボート番号, 展示タイム, 進入, スタートタイミング, 決まり手
    行の並びは元データの成績表と同じ（1着の艇から順）。艇番順ではない。
学習データ/気象データ/{レース場ID}.csv     … 1行 = 1レース（元データ/競走成績 から）
    レースID, レース場ID, 開催日, レース数, 天候, 風向, 風速, 波高
学習データ/選手データ/基本/{適用年}_{適用期}.csv … 1行 = 1選手
    選手登録番号から平均スタートタイミングまで、1コース進入回数から6コース平均スタート順位まで、
    前期級から養成期まで。2連率と3連率もここへ入れる
    2連率: 公式の複勝率と同じ値
    3連率: 1〜6コースの1着・2着・3着回数の合計 ÷ 出走回数 × 100。小数第2位以下は切り捨て
学習データ/選手データ/成績/{適用年}_{適用期}.csv … 1行 = 1選手
    選手登録番号, 適用年, 適用期, コース別の着回数と事故回数, コースなし回数, 出身地
学習データ/モーターデータ/{レース場ID}.csv … 1行 = 1艇
学習データ/ボートデータ/{レース場ID}.csv   … 1行 = 1艇
    レースID, レース場ID, 開催日, 艇番, モーター番号またはボート番号, 出走回数, 2連対率, 3連対率, 履歴あり
    そのレースより前の、同じ場の同じ番号の成績。番号が180日以上使われなければ新しい機材として数え直す
    履歴がない行は 履歴あり=0、2連対率と3連対率は空欄。成績が0%の行とは分ける

つなぎ方:
    競争成績 と 気象 … レースID
    競争成績 と 選手 … 選手登録番号 + 開催日の年と期（1〜6月 前期 / 7〜12月 後期）

レースID: 開催日-場コード-レース（2025年10月1日 大村(24) 2R → 20251001-24-02）
レース場ID: 場名。ファイル名と同じ（大村.csv の中はすべて 大村）

競争成績・気象の値は元データの表記のまま。元データに記録がない欄（"." や "K"）だけ空欄にする。
    レース数: 何レース目か（1〜12）
    着順: 1〜6 / F フライング / L0,L1 出遅れ / S0〜S2 失格 / K0,K1 欠場 / 0 元データで 00 の艇
    スタートタイミング: 秒。フライングは F0.01、出遅れは L1.05 のように文字が付く
    決まり手: 1着艇の勝ち方。同じレースの全艇に同じ値が入る
    風速: m / 波高: cm
着順・進入・スタートタイミング・決まり手はレース後に決まる値。予測するレース自身の入力には使わない。

選手データは適用期間が始まる前に集計が終わった公式値なので、入力に使ってよい。
    例: 2025年前期（1〜6月に適用）= 2024年5月〜10月の成績
    複勝率は2着以内に入った割合(%)。2012年前期より前と、公式ファイルに載っていない選手の行はない。
    レイアウト: https://www.boatrace.jp/owpc/pc/extra/data/layout.html
    2014年前期までは出身地がなく、1行410バイト。それ以降は416バイト。

想定した形に合わない行が1行でもあれば、読み飛ばさずにエラーで止まる。

使い方:
    python 学習データ/BuildTrainData.py
"""
from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
RACE_SOURCE = OUT_DIR.parent / "元データ" / "競走成績"
PLAYER_SOURCE = OUT_DIR.parent / "元データ" / "選手データ"

RESULT_COLS = ["レースID", "レース場ID", "開催日", "レース数", "着順", "艇番", "選手登録番号", "選手名",
               "モーター番号", "ボート番号", "展示タイム", "進入", "スタートタイミング", "決まり手"]
WEATHER_COLS = ["レースID", "レース場ID", "開催日", "レース数", "天候", "風向", "風速", "波高"]

VENUES = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島", "05": "多摩川", "06": "浜名湖",
    "07": "蒲郡", "08": "常滑", "09": "津", "10": "三国", "11": "びわこ", "12": "住之江",
    "13": "尼崎", "14": "鳴門", "15": "丸亀", "16": "児島", "17": "宮島", "18": "徳山",
    "19": "下関", "20": "若松", "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村",
}
MOVES = {"逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ", ""}

BLOCK_BEGIN = re.compile(r"(\d{2})KBGN")
BLOCK_END = re.compile(r"\d{2}KEND")
DATE = re.compile(r"第 ?\d+日 (\d{4})/ ?(\d+)/ ?(\d+) ")
RACE = re.compile(r"(\d+)R .*H\d+m (晴|曇り|雨|雪|霧) 風 ([東西南北]+|無風) ?(\d+)m 波 (\d+)cm")
TABLE_HEAD = re.compile(r"着 艇 登番 .*ﾚｰｽﾀｲﾑ ?(\S*)")
BOAT = re.compile(
    r"(0[0-6]|F|L[01]|S[0-2]|K[01]) ([1-6]) (\d{4}) (\D+) (\d+) (\d+) "  # 着 艇 登番 選手名 モーター ボート
    r"(?:(\d+\.\d\d)|K \.) "                                           # 展示
    r"(?:([1-6]) )?(?:([FL]?\d+\.\d\d)|[LK] \.|\.) "                  # 進入 スタートタイミング
    r"(?:\d\.\d\d\.\d|\. \.)"                                          # レースタイム（出力しない）
)

# ---- 選手データ（固定長、cp932 のバイト数） ----
# 小数点は元データでは省略されている。0: 整数 / 1: 1/10 / 2: 1/100 / None: 文字
PLAYER_FIELDS: list[tuple[str, int, int | None]] = [
    ("選手登録番号", 4, 0), ("選手名", 16, None), ("名前カナ", 15, None), ("支部", 4, None),
    ("級", 2, None), ("年号", 1, None), ("生年月日", 6, None), ("性別", 1, 0), ("年齢", 2, 0),
    ("身長", 3, 0), ("体重", 2, 0), ("血液型", 2, None), ("勝率", 4, 2), ("複勝率", 4, 1),
    ("1着回数", 3, 0), ("2着回数", 3, 0), ("出走回数", 3, 0), ("優出回数", 2, 0), ("優勝回数", 2, 0),
    ("平均スタートタイミング", 3, 2),
    *[(f"{c}コース{name}", size, digits) for c in range(1, 7) for name, size, digits in (
        ("進入回数", 3, 0), ("複勝率", 4, 1), ("平均スタートタイミング", 3, 2), ("平均スタート順位", 3, 2))],
    ("前期級", 2, None), ("前々期級", 2, None), ("前々々期級", 2, None),
    ("前期能力指数", 4, 2), ("今期能力指数", 4, 2),
    ("適用年", 4, 0), ("適用期", 1, 0), ("算出期間自", 8, None), ("算出期間至", 8, None), ("養成期", 3, 0),
    *[(f"{c}コース{name}回数", size, 0) for c in range(1, 7) for name, size in (
        *((f"{place}着", 3) for place in range(1, 7)),
        *((code, 2) for code in ("F", "L0", "L1", "K0", "K1", "S0", "S1", "S2")))],
    *[(f"コースなし{code}回数", 2, 0) for code in ("L0", "L1", "K0", "K1")],
    ("出身地", 6, None),
]
PLAYER_KEYS = ["選手登録番号", "適用年", "適用期"]
PLAYER_COLS = PLAYER_KEYS + [name for name, _, _ in PLAYER_FIELDS if name not in PLAYER_KEYS]
PLAYER_COLS.insert(PLAYER_COLS.index("複勝率") + 1, "2連率")
PLAYER_COLS.insert(PLAYER_COLS.index("2連率") + 1, "3連率")
PLAYER_BASIC_COLS = PLAYER_COLS[: PLAYER_COLS.index("1コース1着回数")]
PLAYER_RESULT_COLS = PLAYER_KEYS + PLAYER_COLS[PLAYER_COLS.index("1コース1着回数") :]
EQUIPMENT_COLS = ["レースID", "レース場ID", "開催日", "艇番", "出走回数", "2連対率", "3連対率"]
RESET_DAYS = 180
RECORD_SIZE = sum(size for _, size, _ in PLAYER_FIELDS)  # 416。2014年前期までは出身地がなく 410
TERMS = {1: "前期", 2: "後期"}


def parse_player_file(path: Path) -> list[dict]:
    """fanYYMM.txt（1期分）→ 選手ごとの行"""
    rows = []
    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        if len(line) not in (RECORD_SIZE, RECORD_SIZE - 6):
            raise ValueError(f"{path} {number}行目: 長さが違います（{len(line)}バイト）")
        row, pos = {}, 0
        for name, size, digits in PLAYER_FIELDS:
            text = "".join(line[pos : pos + size].decode("cp932").split())  # 名前の間の空白も除く
            pos += size
            if digits is None:
                row[name] = text
            elif text.isdigit():
                row[name] = f"{int(text) / 10**digits:.{digits}f}"
            else:
                raise ValueError(f"{path} {number}行目: {name} が数字ではありません: {text!r}")
        row["適用期"] = TERMS[int(row["適用期"])]
        add_place_rates(row)
        for col in ("前々期級", "前々々期級", "出身地"):
            if not row.get(col):
                row[col] = "なし"
        rows.append(row)
    return rows


def rate_text(hits: int, starts: int) -> str:
    """割合(%)。小数第2位以下は切り捨て。出走がなければ空欄"""
    if starts <= 0:
        return ""
    return f"{hits * 1000 // starts / 10:.1f}"


def add_place_rates(row: dict) -> None:
    """2連率は公式の複勝率。3連率はコース別の1〜3着回数から計算する。"""
    row["2連率"] = row["複勝率"]
    starts = int(row["出走回数"])
    top3 = sum(int(row[f"{c}コース{p}着回数"]) for c in range(1, 7) for p in (1, 2, 3))
    row["3連率"] = "0.0" if starts <= 0 else rate_text(top3, starts)


# ---- 競走成績 ----

def parse_race_file(path: Path) -> tuple[list[list], list[list]]:
    """1日分の競走成績ファイル → (競争成績の行, 気象の行)"""
    results, weather = [], []
    file_date = "20" + path.stem[1:]
    venue = date = race = None
    in_table = False
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()

        def fail(reason: str):
            raise ValueError(f"{path} {number}行目: {reason}: {line}")

        if in_table:
            if not line:
                in_table = False
                continue
            m = BOAT.fullmatch(line)
            if m is None:
                fail("成績の行を読み取れません")
            mark, lane, racer, name, motor, boat, exhibition, course, start = m.groups()
            results.append([
                race_id, VENUES[venue], day, race,
                int(mark) if mark.isdigit() else mark, lane, racer, "".join(name.split()),
                motor, boat, exhibition, course, start, move,
            ])
        elif m := BLOCK_BEGIN.fullmatch(line):
            venue, date, race = m[1], None, None
        elif BLOCK_END.fullmatch(line):
            venue = None
        elif m := DATE.match(line):
            date = f"{m[1]}{int(m[2]):02d}{int(m[3]):02d}"
            if date != file_date:
                fail("開催日がファイル名と違います")
        elif re.match(r"\d+R .*H\d+m", line):
            m = RACE.fullmatch(line)
            if m is None or venue not in VENUES or date is None:
                fail("レースの見出しを読み取れません")
            race = int(m[1])
            day = f"{date[:4]}-{date[4:6]}-{date[6:]}"
            race_id = f"{date}-{venue}-{race:02d}"
            weather.append([race_id, VENUES[venue], day, race, *m.groups()[1:]])
        elif line.startswith("着 艇 "):
            m = TABLE_HEAD.fullmatch(line)
            if m is None or m[1] not in MOVES:
                fail("決まり手を読み取れません")
            move = m[1]
        elif line.startswith("-----"):
            if race is None:
                fail("レースの見出しがありません")
            in_table = True
    return results, weather


def write_csv(path: Path, columns: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def build_races() -> None:
    results: dict[str, list[list]] = {v: [] for v in VENUES.values()}
    weather: dict[str, list[list]] = {v: [] for v in VENUES.values()}
    for path in sorted(RACE_SOURCE.rglob("K*.TXT"), key=lambda p: p.name):
        r, w = parse_race_file(path)
        for row in r:
            results[row[1]].append(row)
        for row in w:
            weather[row[1]].append(row)

    lane = RESULT_COLS.index("艇番")
    for venue in VENUES.values():
        # 1レース = 1〜6号艇の6行、レースIDの重複なし
        lanes: dict[str, list[str]] = {row[0]: [] for row in weather[venue]}
        for row in results[venue]:
            lanes[row[0]].append(row[lane])
        if len(lanes) != len(weather[venue]) or any(sorted(v) != list("123456") for v in lanes.values()):
            raise ValueError(f"{venue}: レースの重複、または6艇そろわないレースがあります")
        results[venue].sort(key=lambda row: row[0])  # レース内は元データの並びのまま（安定ソート）
        weather[venue].sort(key=lambda row: row[0])

    for venue in VENUES.values():
        write_csv(OUT_DIR / "競争成績データ" / f"{venue}.csv", RESULT_COLS, results[venue])
        write_csv(OUT_DIR / "気象データ" / f"{venue}.csv", WEATHER_COLS, weather[venue])
        print(f"{venue}: {len(weather[venue]):,}レース / {len(results[venue]):,}艇", flush=True)


def equipment_rows(results: list[list], number_col: str) -> list[list]:
    """各出走について、そのレースより前の同じ番号の2連対率・3連対率。"""
    index = {name: RESULT_COLS.index(name) for name in ("レースID", "レース場ID", "開催日", "着順", "艇番", number_col)}
    history: dict[str, list] = {}
    rows = []
    for row in sorted(results, key=lambda r: (r[index["開催日"]], int(r[index["レースID"]][-2:]), int(r[index["艇番"]]))):
        number = row[index[number_col]]
        day = row[index["開催日"]]
        starts, top2, top3, last = history.get(number, [0, 0, 0, day])
        if (date.fromisoformat(day) - date.fromisoformat(last)).days >= RESET_DAYS:
            starts = top2 = top3 = 0
        rows.append([
            row[index["レースID"]], row[index["レース場ID"]], day, row[index["艇番"]], number,
            starts, rate_text(top2, starts), rate_text(top3, starts), int(starts > 0),
        ])
        mark = str(row[index["着順"]])
        if not mark.startswith("K"):
            place = int(mark) if mark.isdigit() else 0
            history[number] = [starts + 1, top2 + (place in (1, 2)), top3 + (place in (1, 2, 3)), day]
        else:
            history[number] = [starts, top2, top3, day]
    rows.sort(key=lambda r: (r[0], int(r[3])))
    return rows


def build_equipment() -> None:
    for venue in VENUES.values():
        with open(OUT_DIR / "競争成績データ" / f"{venue}.csv", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header != RESULT_COLS:
                raise ValueError(f"{venue}: 競争成績の列が想定と違います")
            results = list(reader)
        for folder, column in (("モーターデータ", "モーター番号"), ("ボートデータ", "ボート番号")):
            write_csv(
                OUT_DIR / folder / f"{venue}.csv",
                ["レースID", "レース場ID", "開催日", "艇番", column, "出走回数", "2連対率", "3連対率", "履歴あり"],
                equipment_rows(results, column),
            )
        print(f"{venue}: モーター・ボート {len(results):,}艇", flush=True)


def build_players() -> None:
    for path in sorted(PLAYER_SOURCE.rglob("fan*.txt"), key=lambda p: p.name):
        rows = sorted(parse_player_file(path), key=lambda row: int(row["選手登録番号"]))
        terms = {(row["適用年"], row["適用期"]) for row in rows}
        if len(terms) != 1 or len({row["選手登録番号"] for row in rows}) != len(rows):
            raise ValueError(f"{path}: 期が混ざっているか、選手が重複しています")
        year, term = terms.pop()
        write_csv(OUT_DIR / "選手データ" / "基本" / f"{year}_{term}.csv", PLAYER_BASIC_COLS,
                  [[row[c] for c in PLAYER_BASIC_COLS] for row in rows])
        write_csv(OUT_DIR / "選手データ" / "成績" / f"{year}_{term}.csv", PLAYER_RESULT_COLS,
                  [[row[c] for c in PLAYER_RESULT_COLS] for row in rows])
        print(f"{year}_{term}: {len(rows):,}選手", flush=True)


def main() -> None:
    build_races()
    build_equipment()
    build_players()


if __name__ == "__main__":
    main()
