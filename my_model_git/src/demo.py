"""Train a tiny character model on a repeating pattern without external data."""
import torch
from model import GPT
from optim import Adam


def main():
    torch.manual_seed(451)
    torch.set_num_threads(1)
    alphabet = "abcd"
    tokens = torch.arange(128) % len(alphabet)
    windows = tokens.unfold(0, 17, 1)[:16]
    x, y = windows[:, :-1], windows[:, 1:]
    model = GPT(V=len(alphabet), T=16, d=32, L=1, n_head=2)
    optimizer = Adam(model.parameters(), lr=0.003)
    for step in range(60):
        optimizer.zero_grad()
        _, loss = model(x, y)
        if step in (0, 59):
            print(f"Step {step+1}: training loss = {loss.item():.4f}")
        loss.backward()
        optimizer.step()
    model.eval()
    sequence = model.generate(x[:1, :4], 24, temperature=0.5)
    print("Sample:", "".join(alphabet[i] for i in sequence[0].tolist()))


if __name__ == "__main__":
    main()
