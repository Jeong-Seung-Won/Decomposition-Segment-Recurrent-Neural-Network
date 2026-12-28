"""Check that DASR builds, trains and predicts, using synthetic periodic data.

The data and settings here are for illustration. They are not the settings
or the KOMPSAT data behind the results in the paper.
"""
import math

import torch
import torch.nn as nn

from DASR import DASR

BATCH_SIZE = 60
CHANNELS = 6      # six orbital elements
SEQ_LEN = 120
PRED_LEN = 60
PATCH_LEN = 20
STEPS = 400


def make_batch(batch_size=BATCH_SIZE):
    """Noisy sinusoids with a 97-minute period, sampled every minute."""
    t = torch.arange(SEQ_LEN + PRED_LEN).float().view(1, -1, 1)
    phase = 2 * math.pi * torch.rand(batch_size, 1, CHANNELS)
    series = 0.5 + 0.4 * torch.sin(2 * math.pi * t / 97 + phase)
    series = series + 0.005 * torch.randn_like(series)
    return series[:, :SEQ_LEN], series[:, SEQ_LEN:]


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DASR(
        batch_size=BATCH_SIZE,
        input_dim=128,
        enc_in=CHANNELS,
        rank=[1, 3, 60, 1],
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        patch_len=PATCH_LEN,
        nhead=6,
        dropout=0.1,
        hidden_dim=64,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.MSELoss()

    model.train()
    for step in range(1, STEPS + 1):
        x, y = (part.to(device) for part in make_batch())
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step:3d}  train MSE {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        x, y = (part.to(device) for part in make_batch())
        pred = model(x)
    print(f"input {tuple(x.shape)} -> prediction {tuple(pred.shape)}")
    repeat_last = x[:, -1:].expand_as(y)
    print(f"new synthetic batch, DASR MSE                {criterion(pred, y).item():.6f}")
    print(f"new synthetic batch, repeat-last-value MSE   {criterion(repeat_last, y).item():.6f}")


if __name__ == "__main__":
    main()
