"""Compare two consecutive AdamW updates from identical initial states."""

import gc
import math
from dataclasses import replace

import torch

from .cache import batch, cached_rows
from .config import ConfigError
from .experiments import select_batch
from .joint import valid_prefix_indices
from .profiling import UpdateProfile
from .runtime import Failure
from .training import Settings, microbatch_size, read, update


def variant(run, mode):
    sections = dict(run.config.sections)
    sections["training"] = dict(sections["training"], expert_mode=mode)
    settings = Settings.read(sections["training"], 1)
    if run.split_layer != 32 or settings.optimizer != "adamw":
        raise ConfigError("전문가 비교는 공동 학습과 AdamW를 사용합니다.")
    return replace(run, config=replace(run.config, sections=sections))


class RouteCheck(UpdateProfile):
    def __init__(self):
        super().__init__()
        self.forward = {}
        self.replayed = set()

    def route(self, layer, ids, experts, compact=False, tile_rows=0):
        key = (self.chunk, layer)
        # This is a diagnostic pass, outside the throughput benchmark.
        if self.recomputing:
            if not torch.equal(self.forward[key], ids):
                raise Failure(6, f"재계산 중 전문가 배정 변화 {key}")
            self.replayed.add(key)
        else:
            self.forward[key] = ids.detach()
            super().route(layer, ids, experts, compact, tile_rows)

    def selected(self, checkpointing):
        if checkpointing and self.replayed != set(self.forward):
            raise Failure(6, "전문가 재계산 기록 누락")
        for chunk, layer, ids, lengths, _, compact, _ in self.routes:
            if not compact:
                keep = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
                ids = ids.cpu()[keep.flatten()]
            yield f"route/{chunk}/{layer}", ids.cpu()


@torch.no_grad()
def _scores(model, records, settings, limit):
    model.eval()
    size = microbatch_size(settings, len(records), max(len(r["frames"]) for r in records))
    for i in range(0, len(records), size):
        inputs = batch(records[i : i + size], model.cfg, limit, "cuda", split_layer=32)
        semantic, residual = model(*inputs, scores=True)
        valid = valid_prefix_indices(inputs[2])
        yield f"semantic/{i}", semantic.flatten(0, 1).index_select(0, valid).cpu()
        for j in range(residual.size(1)):
            yield f"q{j + 1}/{i}", residual[:, j].cpu()
        del semantic, residual, inputs


def _snapshot(run, records, total):
    settings = Settings.read(run.config.sections["training"], 1)
    torch.manual_seed(settings.seed)
    model = run.model("cuda")
    optimizer = settings.build_optimizer(model.parameters())
    before = {k: p.detach().cpu() for k, p in model.named_parameters()}
    snapshots = {"initial/" + k: v for k, v in before.items()}
    for step in range(2):
        values = {}
        values.update(_scores(model, records, settings, run.limit))
        for group in optimizer.param_groups:
            group["lr"] = settings.rate(step, total)
        trace = RouteCheck()

        def capture(module, _optimizer):
            for name, p in module.named_parameters():
                values["grad/" + name] = p.grad.detach().cpu()

        stats = update(
            model.train(), optimizer, records, settings, run.limit, "cuda",
            capture, profile=trace,
        )
        values.update(trace.selected(settings.checkpointing))
        values["loss"] = torch.tensor([stats["semantic_loss"], *stats["head_loss"]])
        values["rng"] = torch.cuda.get_rng_state()
        for name, param in model.named_parameters():
            after = param.detach().cpu()
            values["delta/" + name] = after - before[name]
            before[name] = after
        for group in ("backbone", "tower"):
            for suffix in ((".a", ".b") if step else (".b",)):
                for kind in ("grad", "delta"):
                    if not any(
                        bool(t.count_nonzero())
                        for key, t in values.items()
                        if key.startswith(f"{kind}/{group}.") and key.endswith(suffix)
                    ):
                        raise Failure(6, f"{step + 1}회차 {kind} {group}{suffix} 변화 없음")
        snapshots.update({f"{step + 1}/{k}": v for k, v in values.items()})
    return snapshots


def _difference(reference, actual):
    if reference.keys() != actual.keys():
        raise Failure(6, "비교 항목 불일치")
    errors = {}
    for key, a in reference.items():
        b = actual[key]
        if b.shape != a.shape or b.dtype != a.dtype:
            raise Failure(6, f"비교 형식 불일치 {key}")
        if not torch.is_floating_point(a):
            if not torch.equal(a, b):
                errors[key] = {"mismatches": int((a != b).sum())}
            continue
        delta = b.float() - a.float()
        if not torch.isfinite(delta).all():
            raise Failure(6, f"비유한 비교값 {key}")
        if delta.count_nonzero():
            norm = a.float().norm().item()
            rounded = torch.nextafter(a, b).float() - a.float()
            l2 = delta.norm().item()
            errors[key] = {
                "max_abs": delta.abs().max().item(),
                "l2": l2,
                "relative_l2": l2 / norm if norm else None,
                "one_ulp_l2": rounded.norm().item(),
                "outside_one_ulp": int((delta.abs() > rounded.abs()).sum()),
            }
    return errors


def compare_updates(run, mode):
    baseline, candidate = variant(run, "dense"), variant(run, mode)
    settings = Settings.read(baseline.config.sections["training"], 1)
    paths, dataset = cached_rows(baseline)
    lengths = [len(read(p)["frames"]) for p in paths]
    chosen = select_batch(lengths, settings, "mixed")
    records = [read(paths[i]) for i in chosen]
    total = math.ceil(len(paths) / len(chosen))

    def sample(current):
        gc.collect()
        torch.cuda.empty_cache()
        return _snapshot(current, records, total)

    reference = sample(baseline)
    repeat = _difference(reference, sample(baseline))
    errors = _difference(reference, sample(candidate))
    review = [
        k for k, v in errors.items()
        if "mismatches" in v or k.startswith("initial/")
        or v["max_abs"] > repeat.get(k, {}).get("max_abs", 0)
        or v["l2"] > repeat.get(k, {}).get("l2", 0)
    ]
    return {
        "expert_mode": mode,
        "dataset": dataset,
        "rows": [i + 1 for i in chosen],
        "seed": settings.seed,
        "checkpointing": settings.checkpointing,
        "compared_tensors": len(reference),
        "baseline_repeat": repeat,
        "candidate_differences": errors,
        "review": review,
        "exact": not errors,
    }
