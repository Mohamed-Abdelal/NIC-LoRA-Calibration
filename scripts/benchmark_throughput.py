"""Phase 0 throughput micro-benchmark (no downloads: randomly initialised models).

Measures real training-step throughput (forward + backward + AdamW step, AMP) on the
local GPU for representative workloads, so per-seed runtime estimates are grounded in
measurements rather than guesses.

Usage:  python scripts/benchmark_throughput.py [--out results/system/throughput.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


def bench(name: str, model: nn.Module, make_batch, n_items: int, steps: int = 30, warmup: int = 8,
          amp_dtype=torch.bfloat16) -> dict:
    dev = "cuda"
    model = model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        inputs, target = make_batch()
        with torch.autocast("cuda", dtype=amp_dtype):
            loss = model(inputs, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {"workload": name, "batch_items": n_items, "steps_timed": steps,
           "sec_per_step": round(dt / steps, 4),
           "items_per_sec": round(n_items * steps / dt, 1),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    del model, opt
    torch.cuda.empty_cache()
    print(json.dumps(res))
    return res


class CEWrap(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x, y):
        return nn.functional.cross_entropy(self.net(x), y)


class HFWrap(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x, y):
        return self.net(input_ids=x, labels=y).loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/system/throughput.json")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    results = []

    # 1) Vision: ResNet-18 (CIFAR-style 32x32 inputs), batch 256.
    import torchvision

    r18 = torchvision.models.resnet18(num_classes=10)
    r18.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    r18.maxpool = nn.Identity()
    bs = 256
    results.append(bench("resnet18_cifar32_bs256", CEWrap(r18),
                         lambda: (torch.randn(bs, 3, 32, 32, device="cuda"),
                                  torch.randint(0, 10, (bs,), device="cuda")), bs))

    # 2) NLP: encoder sequence classification, seq len 128, batch 32 (random init, no download).
    from transformers import BertConfig, BertForSequenceClassification, DistilBertConfig, \
        DistilBertForSequenceClassification

    for tag, model, in [
        ("distilbert_base_seq128_bs32", DistilBertForSequenceClassification(DistilBertConfig(num_labels=4))),
        ("bert_base_seq128_bs32", BertForSequenceClassification(BertConfig(num_labels=4))),
    ]:
        bs, L = 32, 128
        results.append(bench(tag, HFWrap(model),
                             lambda: (torch.randint(0, 30000, (bs, L), device="cuda"),
                                      torch.randint(0, 4, (bs,), device="cuda")), bs))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "amp": "bf16",
                               "results": results}, indent=2))


if __name__ == "__main__":
    main()
