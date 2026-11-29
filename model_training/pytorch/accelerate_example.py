"""Small distributed training example; see accelerate_setup.md for launch commands."""

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from accelerate import Accelerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32, help="Samples per GPU")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.batch_size <= 1024:
        parser.error("--steps must be positive and --batch-size must be between 1 and 1024")

    accelerator = Accelerator()
    torch.manual_seed(42)
    x = torch.randn(1024, 16)
    y = (x.sum(dim=1) > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    print(f"process {accelerator.process_index}/{accelerator.num_processes}: {accelerator.device}", flush=True)
    model.train()
    step = 0
    while step < args.steps:
        for inputs, targets in loader:
            optimizer.zero_grad()
            with accelerator.autocast():
                loss = nn.functional.cross_entropy(model(inputs), targets)
            accelerator.backward(loss)
            optimizer.step()
            mean_loss = accelerator.reduce(loss.detach(), reduction="mean")
            accelerator.print(f"step {step + 1}: mean loss {mean_loss.item():.4f}")
            step += 1
            if step >= args.steps:
                break
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
