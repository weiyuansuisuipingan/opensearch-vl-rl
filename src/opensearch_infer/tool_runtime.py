"""Reliable tool runtime with content-hash caching, budget ledger, SSRF check & pending guard.

Adapted from YYHDBL/PyTRIO-OpenSearch-VL (`agent_tools.py` & `rl_rollout.py`) to
make OpenSearch-VL tool execution deterministic, cost-bounded, and crash-recoverable.
"""

from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlsplit

from PIL import Image, ImageFilter


class BudgetExhausted(RuntimeError):
    """Raised when an external API call budget is exhausted."""


class ToolRuntimeError(RuntimeError):
    """Raised on tool execution or pending-request violations."""


def validate_public_url(url: str) -> None:
    """Reject non-HTTP(S), credentialed, localhost, `.local`, `.internal`, or private IPs."""
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"Invalid public URL: {url!r}")
    host = parsed.hostname.casefold()
    if host == "localhost" or "." not in host or host.endswith((".local", ".internal")):
        raise ValueError(f"Private/local host disallowed: {host!r}")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return
    if not addr.is_global:
        raise ValueError(f"Non-global IP disallowed: {host!r}")


def _to_png_bytes(image: Image.Image) -> bytes:
    rgba = image.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue()


class PendingRequestGuard:
    """Write-ahead `.pending.json` lock preventing duplicate remote charges after crashes."""

    def __init__(self, pending_path: Path) -> None:
        self.pending_path = pending_path

    def acquire(self, metadata: Dict[str, Any]) -> None:
        if self.pending_path.exists():
            raise ToolRuntimeError(f"Unconfirmed pending request exists: {self.pending_path}")
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        self.pending_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")

    def release(self) -> None:
        if self.pending_path.exists():
            self.pending_path.unlink()


class CachedBudgetedToolRuntime:
    """Tool runtime with SHA256 disk caching, persistent call ledger, and CPU visual tools."""

    def __init__(
        self,
        cache_dir: Path,
        image_limit: int = 400,
        text_limit: int = 1500,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = ledger_path if ledger_path is not None else self.cache_dir / "requests.jsonl"
        self.image_limit = image_limit
        self.text_limit = text_limit
        self.stats: Dict[str, int] = {"text_search": 0, "image_search": 0, "cache_hit": 0}

    def cached(self, kind: str, parameters: Dict[str, Any], producer: Callable[[], Any]) -> Any:
        """Return cached result by SHA256(parameters) or execute `producer()` and persist."""
        digest = hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{kind}-{digest}.json"
        if path.exists():
            self.stats["cache_hit"] += 1
            return json.loads(path.read_text(encoding="utf-8"))["result"]
        result = producer()
        path.write_text(
            json.dumps({"at": time.time(), "parameters": parameters, "result": result}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result

    def charge(self, kind: str) -> None:
        """Check budget against persistent JSONL ledger and append attempt before network I/O."""
        rows = (
            [json.loads(line) for line in self.ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if self.ledger_path.exists()
            else []
        )
        limit = self.image_limit if kind == "image_search" else self.text_limit
        used = sum(1 for r in rows if r.get("kind") == kind)
        if used >= limit:
            raise BudgetExhausted(f"{kind} call budget exhausted ({used}/{limit})")
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": time.time(), "kind": kind}) + "\n")
        self.stats[kind] = self.stats.get(kind, 0) + 1

    def execute_local_visual(
        self, name: str, args: Dict[str, Any], images: Dict[str, bytes]
    ) -> Tuple[str, Optional[bytes]]:
        """Execute CPU visual tools (`crop`, `sharpen`) safely with bounds & type validation."""
        ref = args.get("image")
        if ref not in images:
            raise ValueError(f"Unknown image reference: {ref!r}")

        if name == "crop":
            coords = [args[k] for k in ("x", "y", "width", "height")]
            if any(type(v) is not int for v in coords):
                raise ValueError("Crop coordinates must be integers.")
            x, y, width, height = coords
            with Image.open(io.BytesIO(images[ref])) as img:
                if min(x, y) < 0 or min(width, height) < 1 or x + width > img.width or y + height > img.height:
                    raise ValueError(f"Crop box {(x, y, width, height)} out of bounds {(img.width, img.height)}.")
                out_bytes = _to_png_bytes(img.crop((x, y, x + width, y + height)))
            new_ref = f"img_{len(images) + 1}"
            images[new_ref] = out_bytes
            return f"Image cropped successfully. New image ID: {new_ref}.", out_bytes

        if name == "sharpen":
            amount = args.get("amount", 1.5)
            if type(amount) not in (int, float) or amount < 0:
                raise ValueError("Sharpen amount must be non-negative.")
            with Image.open(io.BytesIO(images[ref])) as img:
                percent = int(min(500, round(float(amount) * 100)))
                sharpened = img.convert("RGB").filter(ImageFilter.UnsharpMask(radius=2.0, percent=percent, threshold=3))
                out_bytes = _to_png_bytes(sharpened)
            new_ref = f"img_{len(images) + 1}"
            images[new_ref] = out_bytes
            return f"Image sharpened successfully. New image ID: {new_ref}.", out_bytes

        raise ValueError(f"Unsupported local visual tool: {name!r}")
