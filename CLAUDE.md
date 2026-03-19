# Mechanistic Interpretability 実験環境

## プロジェクト概要

GPT風Transformerの内部動作を解析するための実験環境。
induction head など、Attention機構の解釈可能性を研究する。

## アーキテクチャ

- 1層、4ヘッド、隠れ次元64のMinimalTransformer
- PyTorchのみ使用（HuggingFace等の高レベルライブラリ不使用）
- `W_Q` / `W_K` / `W_V` への直接アクセスが可能

```
MinGPT
├── tok_emb: Embedding (vocab_size → d_model)
├── pos_emb: Embedding (seq_len → d_model)
├── blocks[0]: TransformerBlock
│   ├── attn: MultiHeadAttention
│   │   ├── W_Q  [n_heads, d_model, d_head]  ← 直接アクセス可
│   │   ├── W_K  [n_heads, d_model, d_head]
│   │   ├── W_V  [n_heads, d_model, d_head]
│   │   └── W_O  [n_heads, d_head, d_model]
│   └── ff:   FeedForward
└── lm_head: Linear (d_model → vocab_size)
```

## パッケージ管理

- **uv** を使用
- 実行: `uv run python <script>.py`
- 依存関係の追加: `uv add <package>`
- `uv.lock` は git 管理対象（再現性確保のため）

## タスク

**Induction Head タスク**：`A B C D A → B` パターンの学習

入力シーケンスの末尾に既出トークンを繰り返した時、
モデルは「そのトークンが最初に現れた直後のトークン」を予測する。

## ファイル

| ファイル | 説明 |
|---|---|
| `model.py` | `MinGPT`, `MultiHeadAttention`, `TransformerBlock` の定義 |
| `train.py` | Induction Head タスクの学習スクリプト |
