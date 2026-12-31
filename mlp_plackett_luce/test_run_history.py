import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CAT_COLS, NUM_COLS  # noqa: E402
from dataset import OBSERVED_SIZES, RaceData, fit_encoders, parse_start, prepare, run_windows  # noqa: E402
from lstm import RaceStrengthLSTM  # noqa: E402
from plackett_luce import TRIFECTAS, plackett_luce_nll, trifecta_probs  # noqa: E402


def raw_race(date, racers, places=None):
    """racers を1号艇から順に並べた1レース。places は着順（"F" などは完走扱いにならない）。"""
    places = places or list(range(1, len(racers) + 1))
    return pd.DataFrame([
        {**dict.fromkeys(CAT_COLS, 1), "レースID": f"{date.replace('-', '')}-24-01",
         "開催日": date, "レース数": 1, "艇番": lane, "着順": str(place), "選手登録番号": racer,
         "展示タイム": racer + lane, "進入": lane, "スタートタイミング": 0.095 + 0.075 * lane,
         "決まり手": "差し"}
        for lane, (racer, place) in enumerate(zip(racers, places), 1)
    ])


def make_race(date, racers, places=None):
    return prepare(raw_race(date, racers, places))


class RunHistoryTest(unittest.TestCase):
    def test_chronology_and_limit(self):
        # 入力の行順ではなく同日のレース番号順。別選手と未来の走は使わない。
        df = pd.DataFrame({
            "選手登録番号": [10, 20, 10, 10, 10],
            "開催日": ["2024-01-01"] * 3 + ["2023-12-31", "2024-01-02"],
            "レース数": ["10", "1", "2", "12", "1"],
        })
        np.testing.assert_array_equal(run_windows(df, 2), [
            [3, 2, 0], [1, -1, -1], [3, 2, -1], [3, -1, -1], [2, 0, 4],
        ])

    def test_history_crosses_year_but_not_racers(self):
        history = make_race("2023-12-31", [10, 20, 30])
        target = make_race("2024-01-01", [20, 40, 50, 60], places=[2, "F", 1, 3])
        data = RaceData(target, fit_encoders(history), np.zeros(len(NUM_COLS)),
                        np.ones(len(NUM_COLS)), history=history, history_runs=2,
                        observed_features=list(OBSERVED_SIZES))
        self.assertEqual(len(data), 1)
        self.assertEqual(data.run_len.tolist(), [[2, 1, 1, 1, 0, 0]])
        self.assertEqual(data.boats.tolist(), [[1, 2, 3, 4, 0, 0]])
        self.assertEqual(data.mask.tolist(), [[True] * 4 + [False] * 2])
        # 2号艇は F。着順は 3号艇 → 1号艇 → 4号艇。
        self.assertEqual(data.order.tolist(), [[2, 0, 3, -1, -1, -1]])
        self.assertEqual(data.order_len.tolist(), [3])

        batch = next(data.batches(8))
        self.assertEqual(batch.cat.shape, (1, 6, 3, len(CAT_COLS)))
        # 1号艇の選手 (20) は前年に2号艇で出走 → 今回 → パディング
        self.assertEqual(batch.num[0, 0, :, NUM_COLS.index("展示タイム")].tolist(), [22, 21, 0])
        # 実測値は過去走（前年に2コースから2着）だけに入り、今回と履歴のない艇には入らない
        n = sum(OBSERVED_SIZES.values())
        self.assertEqual(batch.num[..., -n:].abs().sum().item(), 0)
        observed = next(data.batches(8, observed_rate=1.0)).num[..., -n:]
        torch.testing.assert_close(observed[0, 0, 0], torch.tensor([
            0.6, 0, 1,                # 着順
            0, 1, 0, 0, 0, 0,         # 進入
            1, 0.6,                   # ST: 0.245秒、レース内2位
            0, 1, 0, 0, 0, 0,         # 決まり手
        ]), atol=1e-5, rtol=0)
        self.assertEqual(observed[0, 0, 1:].abs().sum().item(), 0)
        self.assertEqual(observed[0, 1:].abs().sum().item(), 0)

    def test_current_result_never_leaks_into_input(self):
        history = make_race("2023-12-31", [10, 20, 30, 40])
        inputs = []
        for places, course in (([1, 2, 3, 4], 1), ([4, 3, "F", 1], 6)):
            target = make_race("2024-01-01", [10, 20, 30, 40], places)
            target[["進入", "スタートタイミング", "決まり手"]] = [course, 0.01 * course, "逃げ"]
            data = RaceData(target, fit_encoders(history), np.zeros(len(NUM_COLS)),
                            np.ones(len(NUM_COLS)), history=history, observed_features=list(OBSERVED_SIZES))
            inputs.append(next(data.batches(8, observed_rate=1.0)))
        torch.testing.assert_close(inputs[0].num, inputs[1].num)
        torch.testing.assert_close(inputs[0].cat, inputs[1].cat)

    def test_finish_order_rows_are_reordered_by_lane(self):
        raw = raw_race("2024-01-01", [10, 20, 30, 40, 50, 60], places=[1, 6, 3, 5, 2, 4])
        by_finish = prepare(raw.sort_values("着順"))  # CSV は1着の艇から並ぶ
        self.assertEqual(by_finish["艇番"].tolist(), [1, 2, 3, 4, 5, 6])
        data = RaceData(by_finish, fit_encoders(by_finish), np.zeros(len(NUM_COLS)), np.ones(len(NUM_COLS)))
        self.assertEqual(data.boats.tolist(), [[1, 2, 3, 4, 5, 6]])
        self.assertEqual(data.order.tolist(), [[0, 4, 2, 5, 3, 1]])

    def test_parse_start(self):
        start = parse_start(pd.Series(["0.25", "F0.01", "L1.05", None]))
        np.testing.assert_allclose(start, [0.25, -0.01, 1.05, np.nan])

    def test_absent_removed_and_flying_excluded_from_loss(self):
        race = make_race("2024-01-01", [10, 20, 30, 40, 50, 60], places=["K0", 2, "F", 1, 3, 4])
        self.assertEqual(race["艇番"].tolist(), [2, 3, 4, 5, 6])  # 欠場艇はデータから除く
        data = RaceData(race, fit_encoders(race), np.zeros(len(NUM_COLS)), np.ones(len(NUM_COLS)))
        z = torch.randn(1, 6, requires_grad=True)
        plackett_luce_nll(z, data.order, data.order_len).sum().backward()
        flying = data.boats[0].tolist().index(3)
        self.assertEqual(z.grad[0, flying].item(), 0)  # F艇は損失に関与しない
        self.assertEqual((z.grad != 0).sum().item(), 4)

    def test_independent_boats_and_right_padding(self):
        torch.manual_seed(7)
        model = RaceStrengthLSTM([4], 2, hidden_dim=8, activation="silu").eval()
        cat = torch.ones(1, 4, 3, 1, dtype=torch.long)
        num = torch.randn(1, 4, 3, 2, requires_grad=True)
        lengths = torch.tensor([[1, 3, 2, 0]])
        scores = model(cat, num, lengths)
        for boat, length in enumerate([1, 3, 2]):
            single = model(cat[:, boat:boat+1, :length], num[:, boat:boat+1, :length],
                           lengths[:, boat:boat+1])
            torch.testing.assert_close(scores[:, boat:boat+1], single)
        scores[:, :3].sum().backward()
        self.assertTrue(torch.isfinite(model.lstm.weight_ih_l0.grad).all())
        self.assertGreater(num.grad[0, 1, 0].abs().sum().item(), 0)
        self.assertEqual(num.grad[0, 0, 1:].abs().sum().item(), 0)


class PlackettLuceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.z = torch.randn(3, 6, dtype=torch.double, requires_grad=True)
        self.boats = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [1, 3, 4, 6, 0, 0]])
        self.mask = self.boats > 0
        # 全艇完走 / 1号艇と5号艇が F / 4艇立てで全艇完走
        self.order = torch.tensor([[2, 0, 5, 1, 4, 3], [3, 1, 5, 2, -1, -1], [1, 0, 3, 2, -1, -1]])
        self.order_len = torch.tensor([6, 4, 4])
        self.finished = torch.zeros(3, 6, dtype=torch.bool)
        for race, n in enumerate(self.order_len):
            self.finished[race, self.order[race, :n]] = True

    def test_nll_matches_sequential_choice(self):
        nll = plackett_luce_nll(self.z, self.order, self.order_len)
        for race in range(3):
            left = self.order[race, :self.order_len[race]].tolist()
            expected = 0.0
            while left:  # 残っている完走艇の中から、着順どおりに1艇ずつ選ぶ
                expected -= self.z[race, left[0]].item()
                expected += math.log(sum(math.exp(self.z[race, i].item()) for i in left))
                left.pop(0)
            self.assertAlmostEqual(nll[race].item(), expected, places=10)
        nll.sum().backward()
        self.assertTrue(torch.isfinite(self.z.grad).all())
        # F の艇と空き枠は損失に関与しない
        self.assertEqual(self.z.grad[~self.finished].abs().sum().item(), 0)

    def test_trifecta_probs(self):
        probs = trifecta_probs(self.z, self.mask)
        torch.testing.assert_close(probs.sum(1), torch.ones(3, dtype=torch.double))
        strength = self.z.detach().exp() * self.mask
        for race in range(3):
            for col, (a, b, c) in enumerate(TRIFECTAS.tolist()):
                s = strength[race]
                expected = (s[a] / s.sum()) * (s[b] / (s.sum() - s[a])) * (s[c] / (s.sum() - s[a] - s[b]))
                self.assertAlmostEqual(probs[race, col].item(), expected.item(), places=12)
        # 空き枠を含む組は 0。4艇立てなら 4P3 = 24 通り
        self.assertEqual((probs[2] > 0).sum().item(), len(list(itertools.permutations(range(4), 3))))


if __name__ == "__main__":
    unittest.main()
