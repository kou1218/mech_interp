"""
Induction Head training script.

Task: given a sequence  [a, b, c, d, ..., a]
      predict the token that followed the first occurrence of 'a' → b

This is the canonical "A B C D A → B" pattern used in mechanistic
interpretability research to study induction heads.

Usage:
    uv run python train.py
"""

import random
import torch
import torch.nn.functional as F
from model import MinGPT

# ─── Hyperparameters ──────────────────────────────────────────────────────────
VOCAB_SIZE = 20       # number of distinct tokens
PREFIX_LEN = 9        # length of the random prefix  (e.g. [a, b, c, d, e, f, g, h, i])
SEQ_LEN    = PREFIX_LEN + 2  # prefix + repeat token + (the model predicts this last pos)
# full input:  [tok_0, tok_1, ..., tok_{PREFIX_LEN-1}, tok_0]   length = PREFIX_LEN+1
# full target: cross-entropy loss at the last position → tok_1

BATCH_SIZE = 128
LR         = 1e-3
N_STEPS    = 3000
LOG_EVERY  = 100
SAVE_PATH  = "checkpoint.pt"
# ─────────────────────────────────────────────────────────────────────────────


def make_batch(
    batch_size: int,
    prefix_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a batch of induction-head examples.

    Each example:
        input  : [r_0, r_1, ..., r_{L-1}, r_0]       length = L+1
        target :  r_1   (the token that followed r_0 the first time)

    Returns:
        x  : (batch, prefix_len+1)  — input token indices
        y  : (batch,)               — target token index
    """
    # Random prefixes: each row is a permutation-like sequence of length prefix_len
    # We ensure the "trigger" token (first token) does NOT appear elsewhere in
    # the prefix, so the task is unambiguous.
    rows_x = []
    rows_y = []
    for _ in range(batch_size):
        trigger = random.randint(0, vocab_size - 1)
        # Fill remaining positions with tokens ≠ trigger
        others = [t for t in range(vocab_size) if t != trigger]
        suffix = random.choices(others, k=prefix_len - 1)
        prefix = [trigger] + suffix          # [trigger, tok_1, ..., tok_{L-1}]
        x = prefix + [trigger]               # append trigger again at the end
        rows_x.append(x)
        rows_y.append(prefix[1])             # answer is tok_1

    x_t = torch.tensor(rows_x, dtype=torch.long, device=device)
    y_t = torch.tensor(rows_y, dtype=torch.long, device=device)
    return x_t, y_t


def evaluate(model: MinGPT, device: torch.device, n_batches: int = 20) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = make_batch(BATCH_SIZE, PREFIX_LEN, VOCAB_SIZE, device)
            logits, _ = model(x)
            pred = logits[:, -1, :].argmax(dim=-1)  # prediction at last position
            correct += (pred == y).sum().item()
            total += y.size(0)
    model.train()
    return correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model = MinGPT(
        vocab_size=VOCAB_SIZE,
        seq_len=PREFIX_LEN + 1,   # input length
        d_model=64,
        n_heads=4,
        n_layers=1,
        d_ff=256,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # ── Training loop ──────────────────────────────────────────────────────
    model.train()
    for step in range(1, N_STEPS + 1):
        x, y = make_batch(BATCH_SIZE, PREFIX_LEN, VOCAB_SIZE, device)

        logits, _ = model(x)                    # (B, T, V)
        loss = F.cross_entropy(logits[:, -1, :], y)  # loss at last token only

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % LOG_EVERY == 0:
            acc = evaluate(model, device)
            print(f"step {step:4d}/{N_STEPS}  loss={loss.item():.4f}  acc={acc:.3f}")

    # ── Final evaluation ───────────────────────────────────────────────────
    final_acc = evaluate(model, device, n_batches=50)
    print(f"\nFinal accuracy: {final_acc:.4f}")

    torch.save(
        {"model_state": model.state_dict(), "config": {
            "vocab_size": VOCAB_SIZE,
            "seq_len": PREFIX_LEN + 1,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 1,
            "d_ff": 256,
        }},
        SAVE_PATH,
    )
    print(f"Saved checkpoint → {SAVE_PATH}")

    # ── Quick interpretability sanity check ────────────────────────────────
    print("\n--- Weight matrix shapes (for interpretability) ---")
    attn = model.blocks[0].attn
    print(f"W_Q: {tuple(attn.W_Q.shape)}  (n_heads, d_model, d_head)")
    print(f"W_K: {tuple(attn.W_K.shape)}")
    print(f"W_V: {tuple(attn.W_V.shape)}")
    print(f"W_O: {tuple(attn.W_O.shape)}  (n_heads, d_head, d_model)")


if __name__ == "__main__":
    main()
