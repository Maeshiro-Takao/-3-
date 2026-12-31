from __future__ import annotations

import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


class RaceStrengthLSTM(nn.Module):
    """
    各艇の選手ごとに過去走から今回の出走までを単方向LSTMに通す。
    今回のステップの出力 → 活性化 → log(強さ) 1値。
    """

    def __init__(
        self,
        vocab_sizes: list[int],
        n_num: int,
        emb_dim: int = 8,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        n_layers = max(int(n_layers), 1)
        self.embeddings = nn.ModuleList(
            [nn.Embedding(v, emb_dim, padding_idx=0) for v in vocab_sizes]
        )
        self.lstm = nn.LSTM(
            input_size=emb_dim * len(vocab_sizes) + n_num,
            hidden_size=int(hidden_dim),
            num_layers=n_layers,
            batch_first=True,
            dropout=float(dropout) if n_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(int(hidden_dim), 1)

    def forward(self, cat: torch.Tensor, num: torch.Tensor, run_len: torch.Tensor) -> torch.Tensor:
        """
        cat, num: (B, N, T, 特徴数)  T は古い順の出走（右パディング）
        run_len:  (B, N)  今回を含む系列長
        return log(強さ) (B, N)。空き枠の値は無意味なので、使う側でマスクする。
        """
        x = torch.cat([e(cat[..., i]) for i, e in enumerate(self.embeddings)] + [num], dim=-1)
        # 艇間で状態を共有しない。単方向なので今回より後の右パディングは無影響。
        out, _ = self.lstm(x.flatten(0, 1))
        last = run_len.flatten().clamp_min(1) - 1
        current = out[torch.arange(len(last), device=last.device), last]
        return self.head(self.drop(self.act(current))).view(run_len.shape)
