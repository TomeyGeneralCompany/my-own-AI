"""Next-token and controller-prefix training with honest independent validation."""
from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from .tokenizer import ByteBPE
from .model import AncestorModel


@dataclass
class TrainConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    max_grad_norm: float = 1.0
    microbatch: int = 1
    accumulation: int = 1
    block_size: int = 1024


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if not device or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def cpu_supports_fast_bf16() -> bool:
    """Only enable CPU bfloat16 when hardware AVX-512/AMX BF16 instructions exist."""
    amx_check = getattr(torch.cpu, "_is_amx_tile_supported", None)
    if callable(amx_check):
        try:
            if amx_check():
                return True
        except Exception:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("flags"):
                    flags = set(line.split())
                    if "avx512_bf16" in flags or "amx_bf16" in flags:
                        return True
                    break
        except OSError:
            pass
    return False


def resolve_precision(precision: str | None, device: torch.device) -> str:
    mode = (precision or "auto").lower()
    if mode not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError(f"Unsupported precision mode: {precision}")
    if mode == "auto":
        if device.type == "cuda":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        if device.type == "cpu":
            return "bf16" if cpu_supports_fast_bf16() else "fp32"
        return "fp32"
    if mode == "fp16" and device.type == "cpu":
        return "fp32"
    return mode


def detect_physical_cores() -> int:
    """Detect physical CPU cores so hyperthreading does not thrash dense GEMM cache."""
    topology = Path("/sys/devices/system/cpu")
    if topology.is_dir():
        pairs: set[tuple[str, str]] = set()
        for cpu_dir in topology.glob("cpu[0-9]*"):
            core_file = cpu_dir / "topology" / "core_id"
            pkg_file = cpu_dir / "topology" / "physical_package_id"
            if core_file.is_file() and pkg_file.is_file():
                try:
                    pairs.add((pkg_file.read_text().strip(), core_file.read_text().strip()))
                except OSError:
                    pass
        if pairs:
            return len(pairs)
    logical = os.cpu_count() or 1
    return max(1, logical)


def configure_cpu_threads(threads: int = 0) -> int:
    target = threads if threads and threads > 0 else detect_physical_cores()
    target = max(1, int(target))
    torch.set_num_threads(target)
    return target


def masked_next_token_loss(logits: torch.Tensor, targets: torch.Tensor,
                           mask: torch.Tensor | None = None) -> torch.Tensor:
    if logits.shape[:2] != targets.shape:
        raise ValueError("Logits and target dimensions mismatch")
    losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                             targets.reshape(-1), reduction="none").reshape(targets.shape)
    if mask is None:
        return losses.mean()
    if mask.shape != targets.shape or not bool((mask >= 0).all()):
        raise ValueError("Invalid loss mask")
    denom = mask.sum()
    if denom.item() <= 0:
        raise ValueError("Loss mask has no active target positions")
    return (losses * mask).sum() / denom


def collate_padded_batches(
    items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length (1, T_i) lessons into a single (B, max_T) batch with 0.0 mask on pads."""
    if not items:
        raise ValueError("Cannot collate an empty batch")
    if len(items) == 1:
        return items[0]
    b = len(items)
    max_t = max(x.size(1) for x, _, _ in items)
    x_out = torch.full((b, max_t), pad_id, dtype=torch.long)
    y_out = torch.zeros((b, max_t), dtype=torch.long)
    m_out = torch.zeros((b, max_t), dtype=torch.float32)
    for idx, (x, y, m) in enumerate(items):
        t = x.size(1)
        x_out[idx, :t] = x[0]
        y_out[idx, :t] = y[0]
        m_out[idx, :t] = m[0]
    return x_out, y_out, m_out


class Trainer:
    def __init__(self, model: AncestorModel, config: TrainConfig, *,
                 device: str | torch.device | None = None,
                 precision: str = "fp32"):
        if config.block_size > model.cfg.context_length:
            raise ValueError("Training block is longer than model context")
        if min(config.microbatch, config.accumulation) < 1:
            raise ValueError("Invalid batch size")
        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = resolve_device(device)
            model = model.to(self.device)
        self.model = model
        self.config = config
        self.precision = resolve_precision(precision, self.device)
        self._amp_dtype = (
            torch.bfloat16 if self.precision == "bf16"
            else torch.float16 if self.precision == "fp16"
            else None
        )
        self._scaler = (
            torch.amp.GradScaler("cuda")
            if self.device.type == "cuda" and self.precision == "fp16"
            else None
        )
        opt_kwargs = dict(
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )
        if self.device.type == "cuda":
            try:
                self.optimizer = torch.optim.AdamW(model.parameters(), fused=True, **opt_kwargs)
            except (TypeError, RuntimeError):
                self.optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)
        else:
            self.optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)
        self.completed_updates = 0
        self.tokens_seen = 0

    def _autocast(self):
        if self._amp_dtype is None:
            return nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype)

    def _to_device(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None):
        non_blocking = self.device.type == "cuda"
        if x.device != self.device:
            x = x.to(self.device, non_blocking=non_blocking)
        if y.device != self.device:
            y = y.to(self.device, non_blocking=non_blocking)
        if mask is not None and mask.device != self.device:
            mask = mask.to(self.device, non_blocking=non_blocking)
        return x, y, mask

    def _finish_optimizer_step(self) -> None:
        if self._scaler is not None:
            self._scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        if not torch.isfinite(norm):
            self.optimizer.zero_grad(set_to_none=True)
            if self._scaler is not None:
                self._scaler.update()
            raise FloatingPointError("Non-finite gradient norm")
        if self._scaler is not None:
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            self.optimizer.step()

    def step(self, batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]) -> float:
        if len(batches) != self.config.accumulation:
            raise ValueError("Expected complete gradient accumulation cycle")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        tokens = 0
        for x, y, mask in batches:
            if x.shape != y.shape or x.ndim != 2 or x.size(0) != self.config.microbatch:
                raise ValueError("Invalid training batch")
            x, y, mask = self._to_device(x, y, mask)
            with self._autocast():
                logits = self.model(x)
                loss = masked_next_token_loss(logits.float() if self._amp_dtype is not None else logits, y, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaled = loss / len(batches)
            if self._scaler is not None:
                self._scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total += float(loss.detach())
            tokens += int(x.numel())
        self._finish_optimizer_step()
        self.completed_updates += 1
        self.tokens_seen += tokens
        return total / len(batches)

    def step_batched(
        self,
        batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
        *,
        cursor_increment: int | None = None,
    ) -> float:
        """Token-weighted batched/accumulated optimizer step without mutating TrainConfig."""
        if not batches:
            raise ValueError("Expected at least one microbatch")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        all_masked = all(mask is not None for _, _, mask in batches)
        total_weight = 0.0
        if all_masked:
            total_weight = sum(float(mask.sum().item()) for _, _, mask in batches if mask is not None)
            if total_weight <= 0.0:
                raise ValueError("Loss mask has no active target positions")
        total_loss_weighted = 0.0
        tokens = 0
        for x, y, mask in batches:
            if x.shape != y.shape or x.ndim != 2 or x.size(0) < 1:
                raise ValueError("Invalid training batch")
            x, y, mask = self._to_device(x, y, mask)
            with self._autocast():
                logits = self.model(x)
                logits_f = logits.float() if self._amp_dtype is not None else logits
                losses = F.cross_entropy(
                    logits_f.reshape(-1, logits_f.size(-1)),
                    y.reshape(-1),
                    reduction="none",
                ).reshape(y.shape)
                if all_masked and mask is not None:
                    if mask.shape != y.shape or not bool((mask >= 0).all()):
                        raise ValueError("Invalid loss mask")
                    mb_loss_sum = (losses * mask).sum()
                    if not torch.isfinite(mb_loss_sum):
                        raise FloatingPointError("Non-finite training loss")
                    scaled = mb_loss_sum / total_weight
                    total_loss_weighted += float(mb_loss_sum.detach())
                    tokens += int(mask.sum().item())
                else:
                    loss = masked_next_token_loss(logits_f, y, mask)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    scaled = loss / len(batches)
                    total_loss_weighted += float(loss.detach())
                    tokens += int(x.numel())
            if self._scaler is not None:
                self._scaler.scale(scaled).backward()
            else:
                scaled.backward()
        self._finish_optimizer_step()
        inc = cursor_increment if cursor_increment is not None else sum(x.size(0) for x, _, _ in batches)
        self.completed_updates += inc
        self.tokens_seen += tokens
        return (total_loss_weighted / total_weight) if all_masked else (total_loss_weighted / len(batches))

    @torch.inference_mode()
    def validate(self, batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]) -> float:
        if not batches:
            raise ValueError("Validation requires held-out data")
        self.model.eval()
        scores = []
        for x, y, mask in batches:
            x, y, mask = self._to_device(x, y, mask)
            with self._autocast():
                logits = self.model(x)
                loss = masked_next_token_loss(logits.float() if self._amp_dtype is not None else logits, y, mask)
            scores.append(float(loss))
        return sum(scores) / len(scores)


def flat_batches(ids: list[int], block_size: int, batch_size: int,
                 *, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor, None]:
    if len(ids) < block_size + 1:
        raise ValueError("Insufficient tokens for training window")
    starts = [rng.randrange(0, len(ids) - block_size) for _ in range(batch_size)]
    x = torch.tensor([ids[i:i + block_size] for i in starts], dtype=torch.long)
    y = torch.tensor([ids[i + 1:i + block_size + 1] for i in starts], dtype=torch.long)
    return x, y, None


def partition_documents(documents: list[tuple[str, str]], train_percent: int = 90,
                        validation_percent: int = 5) -> dict[str, list[tuple[str, str]]]:
    """Split by document identity, not overlapping samples. Lock final test independently."""
    if train_percent <= 0 or validation_percent < 0 or train_percent + validation_percent >= 100:
        raise ValueError("Invalid split")
    if len({name for name, _ in documents}) != len(documents):
        raise ValueError("Duplicate document identity")
    partitions = {"train": [], "validation": [], "test": []}
    from hashlib import sha256
    for item in documents:
        bucket = int(sha256(item[0].encode()).hexdigest()[:8], 16) % 100
        key = "train" if bucket < train_percent else "validation" if bucket < train_percent + validation_percent else "test"
        partitions[key].append(item)
    return partitions


def structured_prefix_batch(tokenizer: ByteBPE, sections: list[tuple[str, str]],
                            max_tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train next-token generation on the derivation, with earlier prefix as context.

    Because logits[t] predicts token[t+1], a target at position j corresponds
    to a loss mask at position j-1.
    """
    if not sections or sections[-1][0] != "<|DERIVE|>":
        raise ValueError("Final structured section must be DERIVE")
    ids = tokenizer.encode_structured(sections) + [tokenizer.special_id("<|END|>")]
    if len(ids) < 2 or len(ids) - 1 > max_tokens:
        raise ValueError("Structured sample exceeds model context")
    derive_marker = tokenizer.special_id("<|DERIVE|>")
    start = ids.index(derive_marker) + 1
    if start >= len(ids) - 1:
        raise ValueError("Empty derivation target")
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    mask = torch.tensor([[1.0 if j + 1 >= start else 0.0 for j in range(len(ids) - 1)]])
    return x, y, mask


def controller_completion_batch(tokenizer: ByteBPE, axioms: str, context: str,
                                task: str, answer: str, max_tokens: int):
    """Teach the answer given axiom/context/question; never train to predict the
    controller's authority prefix as though it were a generated answer."""
    if not task.strip() or not answer.strip():
        raise ValueError("Question and target answer must be nonempty")
    prefix = tokenizer.encode_structured([
        ("<|AXIOM|>", axioms),
        ("<|CONTEXT|>", context),
        ("<|DERIVE|>", task + "\n"),
    ])
    ids = prefix + tokenizer.encode(answer) + [tokenizer.special_id("<|END|>")]
    if len(ids) - 1 > max_tokens:
        raise ValueError("Controller completion exceeds neural context; segment the target")
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    mask = torch.tensor([[1.0 if j + 1 >= len(prefix) else 0.0 for j in range(len(ids) - 1)]])
    return x, y, mask
