"""Optional single-GPU benchmark instrumentation. Read events after the update."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext

import torch
from torch.utils.checkpoint import checkpoint


def routing_stats(
    ids: torch.Tensor, lengths: list[int], experts: int, compact=False, tile_rows=0
) -> dict:
    """Lengths are prefix-state rows, including the prompt and excluding final EOS."""
    width = max(lengths)
    valid = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    ids = ids.cpu()
    total = torch.bincount(ids.flatten(), minlength=experts)
    if len(ids) != (sum(lengths) if compact else valid.numel()):
        raise ValueError("전문가 입력 행 수 불일치")
    padding = (
        torch.zeros_like(total)
        if compact
        else torch.bincount(ids[~valid.flatten()].flatten(), minlength=experts)
    )
    peak = int(total.max())
    slots = experts * peak
    if tile_rows:
        slots = int(((total + tile_rows - 1) // tile_rows).sum()) * tile_rows
    return {
        "compact": compact,
        "tile_rows": tile_rows,
        "valid_rows": sum(lengths),
        "padding_rows": valid.numel() - sum(lengths),
        "assignments": ids.numel(),
        "padding_assignments": int(padding.sum()),
        "max_tokens_per_expert": peak,
        "max_valid_tokens_per_expert": int((total - padding).max()),
        "slots_per_projection": slots,
        "tokens_by_expert": total.tolist(),
        "padding_by_expert": padding.tolist(),
    }


def span(profile, name):
    return nullcontext() if profile is None else profile.measure(name)


def checkpoint_block(profile, name, block, *args, **kwargs):
    if profile is not None:
        # Non-reentrant checkpointing can leave the block before forward returns.
        # The context still closes when recomputation stops early.
        kwargs["context_fn"] = lambda: (nullcontext(), profile.measure(name))
    return checkpoint(block, *args, use_reentrant=False, **kwargs)


class UpdateProfile:
    def __init__(self):
        self.events = []
        self.routes = []
        self.chunk = 0
        self.lengths = []
        self.recomputing = False

    def start_chunk(self, lengths):
        self.chunk += 1
        self.lengths = [n - 1 for n in lengths]

    def route(self, layer, ids, experts, compact=False, tile_rows=0):
        if not self.recomputing:
            # Defer the CPU copy and histogram until after the timed update.
            self.routes.append(
                (self.chunk, layer, ids.detach(), self.lengths, experts, compact, tile_rows)
            )

    @contextmanager
    def measure(self, name):
        previous = self.recomputing
        if previous:
            name = "recompute." + name
        self.recomputing = name.startswith("recompute.")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        before = torch.cuda.memory_allocated()
        start.record()
        try:
            yield
        finally:
            end.record()
            self.recomputing = previous
            self.events.append(
                (name, start, end, before, torch.cuda.memory_allocated())
            )

    def report(self):
        elapsed = defaultdict(float)
        samples = defaultdict(int)
        for name, start, end, before, after in self.events:
            elapsed[name] += start.elapsed_time(end)
            samples[name] = max(samples[name], before, after)
        return {
            "inclusive_ms": dict(elapsed),
            "max_boundary_allocated": dict(samples),
            "routing": [
                {"chunk": chunk, "layer": layer, **routing_stats(*args)}
                for chunk, layer, *args in self.routes
            ],
        }
