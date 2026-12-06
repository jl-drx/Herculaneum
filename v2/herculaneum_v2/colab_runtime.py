"""Google Colab GPU runtime utilities, secret loading, and atomic Drive checkpointing."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
import urllib.error
import urllib.request


@dataclass(frozen=True)
class GPUProfile:
    tier: str
    vram_gb: float
    precision: str
    stos_batch_size: int
    reader_v3_batch_size: int
    grad_checkpointing: bool
    preload_ram_max_gb: float
    num_workers: int


def select_gpu_profile(gpu_name: str | None = None, vram_gb: float | None = None) -> GPUProfile:
    """Select safe, high-throughput defaults for any Google Colab GPU tier."""
    if gpu_name is None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_name = props.name
                vram_gb = props.total_memory / (1024**3)
            else:
                gpu_name = "CPU"
                vram_gb = 0.0
        except Exception:
            gpu_name = "CPU"
            vram_gb = 0.0

    name_u = (gpu_name or "CPU").upper()
    vram = float(vram_gb or 0.0)

    if "H100" in name_u or vram >= 75.0:
        return GPUProfile("H100/A100-80GB", vram or 80.0, "bfloat16", 12, 16, False, 32.0, 6)
    if "A100" in name_u or vram >= 35.0:
        return GPUProfile("A100-40GB", vram or 40.0, "bfloat16", 8, 12, True, 24.0, 4)
    if "L4" in name_u or "A10" in name_u or vram >= 20.0:
        return GPUProfile("L4-24GB", vram or 24.0, "bfloat16", 4, 8, True, 16.0, 4)
    if "V100" in name_u or "T4" in name_u or vram >= 12.0:
        return GPUProfile("T4/V100-16GB", vram or 16.0, "float16", 2, 4, True, 10.0, 2)
    return GPUProfile("CPU", 0.0, "float32", 1, 1, True, 4.0, 0)


def load_secret(name: str, *, required: bool = False) -> str | None:
    """Safely load a token from Colab Secrets or environment without printing it."""
    val = os.environ.get(name)
    if val:
        return val.strip()
    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get(name)
        if secret:
            os.environ[name] = secret.strip()
            return secret.strip()
    except Exception:
        pass
    if required:
        raise RuntimeError(
            f"Missing required secret {name!r}. Add it in Google Colab left sidebar -> "
            f"Secrets (key icon) -> enable notebook access for {name!r}."
        )
    return None


class MissingS3ObjectError(FileNotFoundError):
    """Explicit S3 NoSuchKey (never confused with transient network errors)."""


class TransientFetchError(RuntimeError):
    """Retryable transport/HTTP 5xx/429 failure — never turned into zero-filled CT."""


def fetch_s3_bytes_safe(
    url: str,
    *,
    timeout_s: float = 15.0,
    max_retries: int = 4,
    backoff_s: float = 1.0,
    opener: Callable[..., Any] | None = None,
) -> bytes:
    """Fetch an S3/HTTP object while preserving explicit missing-key vs transient semantics."""
    open_fn = opener or urllib.request.urlopen
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "herculaneum-v2/0.1"})
            with open_fn(req, timeout=timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read(4096).decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code == 404 and "NoSuchKey" in body:
                raise MissingS3ObjectError(f"S3 NoSuchKey: {url}") from None
            if exc.code in {408, 425, 429, 500, 502, 503, 504} and attempt < max_retries:
                last_err = exc
                time.sleep(backoff_s * (2**attempt))
                continue
            raise TransientFetchError(f"HTTP {exc.code} fetching {url}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < max_retries:
                last_err = exc
                time.sleep(backoff_s * (2**attempt))
                continue
            raise TransientFetchError(f"Transport error fetching {url}: {exc}") from exc
    raise TransientFetchError(f"Exhausted retries for {url}: {last_err}")


class AtomicCheckpointManager:
    """Colab-resilient atomic checkpoint saver with automatic Drive pruning."""

    def __init__(self, run_dir: str | Path, *, keep_last_k: int = 2) -> None:
        if keep_last_k < 1:
            raise ValueError("keep_last_k must be >= 1")
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_k = int(keep_last_k)
        self.state_path = self.run_dir / "checkpoint_index.json"

    def _atomic_write_bytes(self, target: Path, payload: bytes) -> None:
        tmp = target.with_suffix(target.suffix + ".partial")
        tmp.write_bytes(payload)
        os.replace(tmp, target)

    def save_blob(
        self,
        step: int,
        payload_bytes: bytes,
        *,
        metric_value: float | None = None,
        higher_is_better: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        ckpt_name = f"step_{step:07d}.pt"
        target = self.run_dir / ckpt_name
        self._atomic_write_bytes(target, payload_bytes)

        index = self.load_index()
        history: list[dict[str, Any]] = list(index.get("steps", []))
        history = [h for h in history if h["step"] != step]
        history.append({"step": int(step), "file": ckpt_name, "metric": metric_value})
        history.sort(key=lambda h: h["step"])

        best = index.get("best")
        is_best = False
        if metric_value is not None:
            if best is None or best.get("metric") is None:
                is_best = True
            elif higher_is_better and metric_value > best["metric"]:
                is_best = True
            elif (not higher_is_better) and metric_value < best["metric"]:
                is_best = True
        if is_best:
            best_path = self.run_dir / "best.pt"
            self._atomic_write_bytes(best_path, payload_bytes)
            best = {"step": int(step), "file": "best.pt", "metric": metric_value}

        # Prune older step checkpoints while retaining last K
        while len(history) > self.keep_last_k:
            old = history.pop(0)
            old_path = self.run_dir / old["file"]
            if old_path.exists():
                old_path.unlink()

        new_index = {
            "latest_step": int(step),
            "latest_file": ckpt_name,
            "best": best,
            "steps": history,
            "metadata": metadata or index.get("metadata", {}),
        }
        self._atomic_write_bytes(
            self.state_path, json.dumps(new_index, indent=2).encode("utf-8")
        )
        return target

    def load_index(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def latest_checkpoint(self) -> Path | None:
        idx = self.load_index()
        fname = idx.get("latest_file")
        if not fname:
            return None
        p = self.run_dir / fname
        return p if p.exists() else None
