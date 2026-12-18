#!/usr/bin/env python3
"""Export a tiny deterministic ONNX MLP used only for inference-service benchmarking."""
from pathlib import Path
import torch


class TinyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 16),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(42)
    out = Path(__file__).resolve().parent.parent / "models" / "tiny_mlp.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = TinyMLP().eval()
    example = torch.randn(1, 64)
    torch.onnx.export(
        model,
        example,
        str(out),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
    )
    print(f"exported {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
