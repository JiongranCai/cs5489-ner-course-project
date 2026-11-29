"""Measure local BERT training capacity with synthetic inputs and no downloads."""

import argparse
import json
import platform
import time
from importlib import metadata

import torch


def benchmark(size, batch, length, steps, precision, device):
    from transformers import BertConfig, BertForTokenClassification

    hidden, layers, heads = (768, 12, 12) if size == "base" else (1024, 24, 16)
    config = BertConfig(vocab_size=28996, hidden_size=hidden, num_hidden_layers=layers,
                        num_attention_heads=heads, intermediate_size=4 * hidden, num_labels=9)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = BertForTokenClassification(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, foreach=False)
    ids = torch.randint(0, config.vocab_size, (batch, length), device=device)
    labels = torch.randint(0, config.num_labels, ids.shape, device=device)
    mask = torch.ones_like(ids)
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss")
        times.append(round(time.perf_counter() - start, 3))
    result = dict(model=size, parameters=sum(p.numel() for p in model.parameters()),
                  batch=batch, subwords=length, precision=precision, steps_seconds=times)
    if device.type == "cuda":
        result.update(peak_allocated_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                      peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 3))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["base", "large"], help="Run full AdamW updates")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=128, help="Subwords per example")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    if args.batch < 1 or args.steps < 1 or not 1 <= args.length <= 512:
        parser.error("Use a positive batch and steps, and a length in 1..512")
    available = torch.cuda.is_available()
    report = {"python": platform.python_version(), "torch": torch.__version__,
              "transformers": metadata.version("transformers"), "cuda_build": torch.version.cuda,
              "cuda_available": available}
    if available:
        free, total = torch.cuda.mem_get_info()
        report.update(gpu=torch.cuda.get_device_name(), total_GiB=round(total / 2**30, 3),
                      free_GiB=round(free / 2**30, 3), bf16=torch.cuda.is_bf16_supported())
    print(json.dumps(report, indent=2), flush=True)
    if args.model:
        if args.device == "cuda" and not available:
            parser.exit(1, "CUDA unavailable in this process\n")
        if args.device == "cuda" and args.precision == "bf16" and not report["bf16"]:
            parser.exit(1, "GPU does not support BF16\n")
        result = benchmark(args.model, args.batch, args.length, args.steps,
                           args.precision, torch.device(args.device))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
