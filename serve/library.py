"""Local .aether model library discovery, header inspection, VRAM fit estimation, and load-option validation.

Reads only the 64 KiB AETHERMF container header, meta JSON, and experts.layout header so scanning a folder of
multi-gigabyte packs completes in milliseconds without touching the GPU.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from serve.engine.modelfile import cache_root
from serve.engine.pack_reader import ModelFile
from serve.util.telemetry import _Nvml, _load_nvml

KNOWN_ARCHES = frozenset({
    "qwen4exp", "qwen35", "qwen35moe", "inkling2", "deepseek41",
    "gemma4", "ernie55", "glm5next", "glm5-next", "hy4flash", "hy_v4_flash",
})

_STATE_LOCK = threading.RLock()
_PICKER_LOCK = threading.Lock()
_SCAN_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}

META_MAX_BYTES = 16 * 1024 * 1024       # cap meta section read at 16 MiB to block corrupt-pack OOM DoS
SCAN_MAX_ENTRIES = 20000                # cap directory entries walked in one library scan
SCAN_BUDGET_S = 2.5                     # cap wall time of a single library scan

ARCH_LABELS = {
    "qwen4exp": "Qwen4 MoE",
    "qwen35": "Qwen3.5",
    "inkling2": "Inkling-2",
    "deepseek41": "DeepSeek-V4.1",
    "gemma4": "Gemma 4",
    "glm5next": "GLM-5",
    "ernie55": "ERNIE 5.5",
    "hy4flash": "Hunyuan 4",
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16", 39: "MXFP4",
    40: "NVFP4", 43: "MXFP8", 46: "MXFP8",
}

ALLOWED_GPU_RE = re.compile(r"^(all|[0-9]+(,[0-9]+)*)$", re.ASCII)
ALLOWED_GPU_MODES = frozenset({"", "peer", "split", "tensor", "pool"})
ALLOWED_KV = frozenset({"", "fp16", "int8", "nvfp4", "fp8", "q4_0", "k8v4"})
ALLOWED_DRAFTERS = frozenset({"", "auto", "off", "dflash2", "dspark", "mtp", "dmtp"})
ALLOWED_PLE_IO = frozenset({"", "direct", "ram"})
ALLOWED_VISION = frozenset({"off", "dynamic", "cpu"})
_SAFE_WIN_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:\\-]+$", re.ASCII)


def _is_ascii_digits(s: str) -> bool:
    return bool(s) and s.isascii() and s.isdigit()


def _clean_text(s: Any, limit: int) -> str:
    txt = re.sub(r"[\x00-\x1f\x7f]+", " ", str(s or "")).strip()
    return txt[:limit]


def _strip_outer_quotes(path: str) -> str:
    """Strip matching outer quotes copied by Windows Explorer 'Copy as path' (Ctrl+Shift+C)."""
    s = path.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _reject_unsafe_path(path: str) -> str:
    """Reject NUL bytes, Windows UNC network shares, and Win32 device paths before any filesystem call."""
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    s = _strip_outer_quotes(path)
    if not s:
        raise ValueError("path is required")
    if "\x00" in s or "\r" in s or "\n" in s:
        raise ValueError("path contains invalid control characters")
    # Block UNC (\\server\share, //server/share), extended (\\?\), and device (\\.\) paths on Windows
    if os.name == "nt" and (s.startswith("\\\\") or s.startswith("//") or s.startswith("\\??\\")):
        raise ValueError("network UNC and device paths are not permitted")
    return s


def library_state_path() -> Path:
    return cache_root() / "library.json"


def _norm_dir(path: str) -> str:
    clean = _reject_unsafe_path(path)
    return os.path.realpath(os.path.abspath(os.path.expanduser(clean)))


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def load_library_state(extra_dirs: list[str] | None = None) -> dict[str, Any]:
    """Read saved library folders and per-model load preferences, optionally merging extra_dirs."""
    with _STATE_LOCK:
        state: dict[str, Any] = {"folders": [], "recursive": True, "model_prefs": {}}
        p = library_state_path()
        try:
            if p.is_file():
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if isinstance(raw.get("folders"), list):
                        state["folders"] = [str(x) for x in raw["folders"] if isinstance(x, str) and x.strip()]
                    if isinstance(raw.get("recursive"), bool):
                        state["recursive"] = raw["recursive"]
                    if isinstance(raw.get("model_prefs"), dict):
                        state["model_prefs"] = raw["model_prefs"]
        except (OSError, ValueError):
            pass
        changed = False
        seen = set()
        clean_folders = []
        for d in state["folders"]:
            try:
                nd = _norm_dir(d)
                k = _path_key(nd)
                if k not in seen:
                    seen.add(k)
                    clean_folders.append(nd)
            except (OSError, ValueError):
                changed = True
        state["folders"] = clean_folders
        for d in extra_dirs or []:
            if not d or not str(d).strip():
                continue
            try:
                nd = _norm_dir(str(d))
            except (OSError, ValueError):
                continue
            key = _path_key(nd)
            if key not in seen and os.path.isdir(nd):
                state["folders"].append(nd)
                seen.add(key)
                changed = True
        if changed:
            save_library_state(state)
        return state


def save_library_state(state: dict[str, Any]) -> None:
    """Atomically persist library preferences to ~/.cache/aether/library.json with Windows retry safety."""
    with _STATE_LOCK:
        p = library_state_path()
        tmp_path: str | None = None
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), prefix=".library-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(state, f, indent=2, ensure_ascii=False)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError:
                        pass
            except Exception:
                raise
            for attempt in range(5):
                try:
                    os.replace(tmp_path, p)
                    tmp_path = None
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except OSError as e:
            print(f"[server] warning: could not save library preferences ({e})", flush=True)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


def add_folder(path: str, *, include_resolved_in_error: bool = True) -> tuple[dict[str, Any], str]:
    """Validate and add a directory to the saved library folders."""
    nd = _norm_dir(path)
    if not os.path.isdir(nd):
        msg = f"directory not found: {nd}" if include_resolved_in_error else "directory not found"
        raise ValueError(msg)
    with _STATE_LOCK:
        state = load_library_state()
        key = _path_key(nd)
        existing = {_path_key(d) for d in state["folders"]}
        if key not in existing:
            state["folders"].append(nd)
            save_library_state(state)
        return state, nd


def remove_folder(path: str) -> dict[str, Any]:
    """Remove a directory from the saved library folders."""
    target = _norm_dir(path)
    tkey = _path_key(target)
    with _STATE_LOCK:
        state = load_library_state()
        state["folders"] = [d for d in state["folders"] if _path_key(d) != tkey]
        save_library_state(state)
        return state


def save_model_pref(model_path: str, opts: dict[str, Any]) -> None:
    with _STATE_LOCK:
        state = load_library_state()
        prefs = state.setdefault("model_prefs", {})
        prefs[os.path.realpath(model_path)] = opts
        save_library_state(state)


def path_in_allowed_folders(file_path: str, folders: list[str]) -> bool:
    """Confirm `file_path` resolves inside one of the configured library folders (blocks traversal, symlinks, UNC)."""
    if not folders:
        return False
    try:
        clean = _reject_unsafe_path(file_path)
        real_file = os.path.normcase(os.path.realpath(clean))
    except (OSError, ValueError):
        return False
    for folder in folders:
        try:
            real_dir = os.path.normcase(os.path.realpath(folder))
            if os.path.commonpath([real_file, real_dir]) == real_dir:
                return True
        except (OSError, ValueError):
            continue
    return False


def detect_hardware() -> dict[str, Any]:
    """Read local GPUs (via NVML, zero CUDA context) and system RAM for VRAM fit estimation."""
    gpus: list[dict[str, Any]] = []
    lib = _load_nvml()
    if lib is not None:
        import ctypes
        cnt = ctypes.c_uint(0)
        try:
            fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount
            if fn(ctypes.byref(cnt)) == 0:
                for i in range(min(cnt.value, 16)):
                    nv = _Nvml(i)
                    if not nv.ok():
                        continue
                    r = nv.read()
                    tot = r.get("mem_total") or 0
                    used = r.get("mem_used") or 0
                    free = max(0, tot - used) if tot else 0
                    gpus.append({
                        "index": i,
                        "name": nv.name() or f"GPU {i}",
                        "total_bytes": tot,
                        "used_bytes": used,
                        "free_bytes": free,
                        "total_gib": round(tot / (1024 ** 3), 2) if tot else 0.0,
                        "free_gib": round(free / (1024 ** 3), 2) if tot else 0.0,
                    })
        except Exception:
            pass
    ram_total = 0
    ram_avail = 0
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total = int(vm.total)
        ram_avail = int(vm.available)
    except Exception:
        pass
    return {
        "gpus": gpus,
        "ram_total_bytes": ram_total,
        "ram_avail_bytes": ram_avail,
        "ram_total_gib": round(ram_total / (1024 ** 3), 1) if ram_total else 0.0,
        "ram_avail_gib": round(ram_avail / (1024 ** 3), 1) if ram_avail else 0.0,
    }


def _describe_quant(mf: ModelFile, meta: dict[str, Any]) -> tuple[str, int, bool]:
    """Inspect experts.layout header and meta for human-readable quant format, Hadamard block size, and KVC1 flag."""
    hadamard = 0
    kv_scales = "kv_scales" in mf.sections
    exp_meta = meta.get("experts") if isinstance(meta.get("experts"), dict) else {}
    if isinstance(exp_meta, dict):
        h = exp_meta.get("nvfp4_hadamard") or exp_meta.get("hadamard") or 0
        if isinstance(h, int) and not isinstance(h, bool) and h > 0:
            hadamard = h
    if not hadamard:
        gguf_kv = meta.get("gguf_kv") if isinstance(meta.get("gguf_kv"), dict) else {}
        h = meta.get("nvfp4_hadamard") or gguf_kv.get("aether.nvfp4_hadamard") or 0
        if isinstance(h, int) and not isinstance(h, bool) and h > 0:
            hadamard = h

    types_seen: set[int] = set()
    is_v8 = False
    if "experts.layout" in mf.sections:
        try:
            off, size = mf.section("experts.layout")
            with open(mf.path, "rb") as f:
                f.seek(off)
                raw = f.read(min(size, 256 * 1024)).decode("utf-8", errors="replace")
            for line in raw.splitlines():
                if line.startswith("# experts v"):
                    try:
                        if int(line[11:].strip().split()[0]) >= 8:
                            is_v8 = True
                    except ValueError:
                        pass
                    continue
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if parts[0] == "e" and len(parts) >= 6:
                    try:
                        types_seen.add(int(parts[3]))
                        types_seen.add(int(parts[4]))
                    except ValueError:
                        pass
                elif len(parts) >= 3 and _is_ascii_digits(parts[0]):
                    try:
                        types_seen.add(int(parts[1]))
                        types_seen.add(int(parts[2]))
                    except ValueError:
                        pass
                if len(types_seen) >= 6:
                    break
        except OSError:
            pass

    if 40 in types_seen and (46 in types_seen or 43 in types_seen):
        q = "Mixed NVFP4+MXFP8 (v8)"
    elif 40 in types_seen:
        q = "NVFP4"
    elif 46 in types_seen or 43 in types_seen:
        q = "MXFP8"
    elif types_seen:
        names = [GGML_TYPE_NAMES.get(t, f"T{t}") for t in sorted(types_seen)[:3]]
        q = " + ".join(names) + (" (v8)" if is_v8 else "")
    else:
        q = _clean_text(meta.get("quant") or "Aether Pack", 64)
    return q, hadamard, kv_scales


def inspect_pack(path: str) -> dict[str, Any]:
    """Read header metadata from one .aether file cleanly (cached by path + size + mtime, bounded against OOM)."""
    try:
        clean = _reject_unsafe_path(path)
        real = os.path.realpath(clean)
        st = os.stat(real)
    except OSError as e:
        raise ValueError(f"cannot read model file: {e.strerror or e}") from None

    ckey = (real, st.st_size, int(st.st_mtime_ns))
    with _STATE_LOCK:
        cached = _SCAN_CACHE.get(ckey)
        if cached is not None:
            return dict(cached)

    try:
        mf = ModelFile(real)
        if "meta" not in mf.sections:
            raise ValueError("missing meta section in .aether pack")
        _, meta_size = mf.section("meta")
        if meta_size > META_MAX_BYTES:
            raise ValueError(f"meta section too large ({meta_size} bytes, limit {META_MAX_BYTES})")
        meta = json.loads(mf.read("meta"))
    except ValueError:
        raise
    except (OSError, KeyError, json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"invalid .aether pack metadata: {e}") from None

    if not isinstance(meta, dict):
        raise ValueError("invalid .aether pack: meta must be a JSON object")
    kv = meta.get("gguf_kv") if isinstance(meta.get("gguf_kv"), dict) else {}
    geo = meta.get("geometry") if isinstance(meta.get("geometry"), dict) else {}
    arch = _clean_text(meta.get("arch") or kv.get("general.architecture") or "unknown", 64) or "unknown"
    name = _clean_text(meta.get("name") or kv.get("general.name") or Path(real).stem, 120) or Path(real).stem

    def _geo_int(*keys: str) -> int:
        for k in keys:
            v = geo.get(k)
            if v is None:
                v = kv.get(f"{arch}.{k}")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return int(v)
        return 0

    layers = _geo_int("block_count", "n_layers")
    experts = _geo_int("expert_count", "n_expert")
    active_experts = _geo_int("expert_used_count", "n_expert_used")
    ctx = _geo_int("context_length") or 131072
    hidden = _geo_int("embedding_length", "n_embd")

    quant_label, hadamard, kv_scales = _describe_quant(mf, meta)

    sections = set(mf.names())
    has_vision = "vision/mmproj" in sections
    drafters: list[str] = []
    if any(s.startswith("dflash2") or s == "draft/dflash2" for s in sections) or meta.get("dflash2") or meta.get("drafter") == "dflash2":
        drafters.append("dflash2")
    if "dspark/gguf" in sections:
        drafters.append("dspark")
    if any("dmtp" in s for s in sections) or meta.get("drafter") == "dmtp":
        drafters.append("dmtp")
    if any("mtp" in s and "dmtp" not in s for s in sections) or meta.get("mtp"):
        drafters.append("mtp")
    if not drafters and any("dflash" in s for s in sections):
        drafters.append("dflash2")

    engram_bytes = 0
    for sname in ("engram", "ple", "ple_table"):
        if sname in mf.sections:
            engram_bytes += mf.sections[sname][1]
    if not engram_bytes and isinstance(meta.get("engram"), dict):
        e_sec = meta["engram"].get("section") or "engram"
        if isinstance(e_sec, str) and e_sec in mf.sections:
            engram_bytes = mf.sections[e_sec][1]
    if not engram_bytes and isinstance(meta.get("tensors"), dict):
        for tname, tinfo in meta["tensors"].items():
            if "per_layer_token_embd" in tname and isinstance(tinfo, dict):
                engram_bytes += int(tinfo.get("bytes") or 0)

    size_bytes = st.st_size
    active_bytes = max(0, size_bytes - engram_bytes)
    size_gib = round(size_bytes / (1024 ** 3), 2)
    engram_gib = round(engram_bytes / (1024 ** 3), 2)
    active_gib = round(active_bytes / (1024 ** 3), 2)

    desc = _clean_text(kv.get("general.description") or meta.get("description") or "", 360)
    if not desc:
        bits = [ARCH_LABELS.get(arch, arch)]
        if layers and experts:
            bits.append(f"{layers}L x {experts}E" + (f" (top-{active_experts})" if active_experts else ""))
        elif layers:
            bits.append(f"{layers} layers")
        bits.append(quant_label + (f" + Hadamard-{hadamard}" if hadamard else ""))
        if drafters:
            bits.append(f"{'/'.join(drafters)} drafter")
        if has_vision:
            bits.append("vision")
        if engram_gib > 0.1:
            bits.append(f"Engram {engram_gib:.1f} GiB")
        desc = " · ".join(bits)

    info = {
        "path": real,
        "filename": os.path.basename(real),
        "name": name,
        "arch": arch,
        "arch_label": ARCH_LABELS.get(arch, arch),
        "compatible": arch in KNOWN_ARCHES,
        "size_bytes": size_bytes,
        "size_gib": size_gib,
        "active_bytes": active_bytes,
        "active_gib": active_gib,
        "engram_bytes": engram_bytes,
        "engram_gib": engram_gib,
        "layers": layers,
        "experts": experts,
        "active_experts": active_experts,
        "hidden": hidden,
        "context_length": ctx,
        "quant": quant_label,
        "hadamard": hadamard,
        "kv_scales": kv_scales,
        "has_vision": has_vision,
        "drafters": drafters,
        "description": desc,
        "mtime": int(st.st_mtime),
    }
    with _STATE_LOCK:
        if len(_SCAN_CACHE) > 256:
            _SCAN_CACHE.clear()
        _SCAN_CACHE[ckey] = dict(info)
    return info


def estimate_fit(pack: dict[str, Any], hw: dict[str, Any], opts: dict[str, Any] | None = None,
                 *, host: str = "127.0.0.1", port: int = 8080) -> dict[str, Any]:
    """Estimate VRAM/RAM residency and suggest smart default load options for `pack` on `hw`."""
    gpus = hw.get("gpus") or []
    ram_avail = float(hw.get("ram_avail_gib") or 0.0)
    ram_total = float(hw.get("ram_total_gib") or 0.0)
    active_gib = float(pack.get("active_gib") or pack.get("size_gib") or 0.0)
    engram_gib = float(pack.get("engram_gib") or 0.0)
    arch = pack.get("arch") or ""
    is_moe = int(pack.get("experts") or 0) > 1
    has_drafter = bool(pack.get("drafters"))
    default_drafter = pack["drafters"][0] if has_drafter else "off"

    rec_gpu = str(gpus[0]["index"]) if gpus else "0"
    rec_mode = ""
    rec_ctx = min(int(pack.get("context_length") or 32768), 32768)
    rec_kv = "fp8" if arch == "deepseek41" else "int8"
    rec_ple = "ram" if (engram_gib > 0 and (ram_avail >= engram_gib + 12.0 or ram_total >= engram_gib + 32.0)) else "direct"
    rec_vision = "dynamic" if pack.get("has_vision") else "off"

    if gpus:
        best_single = max(gpus, key=lambda g: g["total_gib"])
        single_cap = best_single["total_gib"] - 1.2
        if active_gib + 1.0 <= single_cap:
            rec_gpu = str(best_single["index"])
            rec_ctx = min(int(pack.get("context_length") or 131072), 131072 if single_cap - active_gib >= 4.0 else 65536)
        elif len(gpus) >= 2:
            top2 = sorted(gpus, key=lambda g: g["total_gib"], reverse=True)[:2]
            top2.sort(key=lambda g: g["index"])
            pair_cap = (top2[0]["total_gib"] + top2[1]["total_gib"]) - 2.2
            all_cap = sum(g["total_gib"] for g in gpus) - 1.1 * len(gpus)
            if active_gib <= pair_cap:
                rec_gpu = f"{top2[0]['index']},{top2[1]['index']}"
                rec_mode = "peer" if is_moe else "split"
                rec_ctx = min(int(pack.get("context_length") or 131072), 65536 if pair_cap - active_gib >= 2.0 else 32768)
            elif len(gpus) >= 3 and active_gib <= all_cap:
                rec_gpu = "all"
                rec_mode = "peer" if is_moe else "split"
                rec_ctx = min(int(pack.get("context_length") or 131072), 65536 if all_cap - active_gib >= 2.0 else 32768)

    recommended = {
        "gpu": rec_gpu,
        "gpu_mode": rec_mode,
        "kv": rec_kv,
        "max_context": rec_ctx,
        "drafter": default_drafter,
        "spec": 12 if default_drafter == "dflash2" else 0,
        "ple_io": rec_ple if engram_gib > 0 else "",
        "vision": rec_vision,
        "vram_reserve_mib": 256,
        "peer_reserve_mib": 768 if rec_mode == "peer" else 0,
    }

    eff = dict(recommended)
    if opts:
        for k, v in opts.items():
            if v is not None and k in eff:
                eff[k] = v

    # Resolve selected GPUs for fit calculation
    sel_gpus = []
    gstr = str(eff.get("gpu") or "0").strip()
    if gstr == "all":
        sel_gpus = list(gpus)
    else:
        wanted = {int(x.strip()) for x in gstr.split(",") if _is_ascii_digits(x.strip())}
        sel_gpus = [g for g in gpus if g["index"] in wanted]
    if not sel_gpus and gpus:
        sel_gpus = [gpus[0]]

    multi_gpu = len(sel_gpus) > 1 or (gstr == "all" and len(gpus) > 1)
    if not multi_gpu:
        eff["gpu_mode"] = ""
        eff["peer_reserve_mib"] = 0
    elif not eff.get("gpu_mode"):
        eff["gpu_mode"] = "peer" if is_moe else "split"
        eff["peer_reserve_mib"] = 768 if eff["gpu_mode"] == "peer" else 0

    mode = str(eff.get("gpu_mode") or "")
    is_pool = mode == "pool" and len(sel_gpus) > 1
    # Pool mode spawns one full model replica per GPU, so fit is bounded by the smallest selected card
    if is_pool:
        total_vram = min(g["total_gib"] for g in sel_gpus)
        free_vram = min(g["free_gib"] for g in sel_gpus)
        card_count_for_overhead = 1
    else:
        total_vram = sum(g["total_gib"] for g in sel_gpus)
        free_vram = sum(g["free_gib"] for g in sel_gpus)
        card_count_for_overhead = max(1, len(sel_gpus))

    reserve_gib = (
        int(eff.get("vram_reserve_mib") or 256)
        + (int(eff.get("peer_reserve_mib") or 0) if (len(sel_gpus) > 1 and mode == "peer") else 0)
    ) / 1024.0
    overhead_gib = 0.9 * card_count_for_overhead + (0.45 if eff.get("drafter") not in ("", "off") else 0.0)

    ctx_k = max(1.0, float(eff.get("max_context") or 32768) / 1024.0)
    kv_per_32k = {"fp16": 1.35, "int8": 0.72, "fp8": 0.72, "nvfp4": 0.40, "q4_0": 0.40, "k8v4": 0.56}.get(
        str(eff.get("kv") or "int8"), 0.72
    )
    kv_gib = round(kv_per_32k * (ctx_k / 32.0), 2)
    need_vram = round(active_gib + kv_gib + overhead_gib + reserve_gib, 2)
    usable_vram = max(0.0, total_vram - reserve_gib - overhead_gib)
    room_for_weights = usable_vram - kv_gib

    ram_need = round(
        max(0.0, active_gib - max(0.0, room_for_weights))
        + (engram_gib if eff.get("ple_io") == "ram" else 0.0)
        + 2.0,
        1,
    )
    ram_overflow = bool(ram_total > 0 and ram_need > ram_total)

    if not gpus:
        tier, label, gpu_pct, vram_fill_pct = "unknown", "No NVML GPU detected", 0, 0
    elif active_gib + kv_gib <= usable_vram:
        gpu_pct = 100
        vram_fill_pct = max(5, min(99, int(round((need_vram / max(0.1, total_vram)) * 100))))
        if len(sel_gpus) >= 2 and mode:
            mode_tag = {"peer": "Peer", "split": "Split", "tensor": "Tensor", "pool": "Pool"}.get(mode, mode.title())
            tier = "peer"
            label = f"Fits 100% VRAM ({len(sel_gpus)}x {mode_tag})"
        else:
            tier, label = "full", "Fits 100% VRAM"
    elif room_for_weights >= 2.0 and active_gib > 0 and (is_moe or room_for_weights >= 4.0) and not ram_overflow:
        gpu_pct = max(10, min(98, int(round((room_for_weights / active_gib) * 100))))
        vram_fill_pct = 98
        tier, label = "hybrid", f"Hybrid (~{gpu_pct}% VRAM + RAM)"
    elif ram_overflow:
        gpu_pct = max(0, min(98, int(round((max(0.0, room_for_weights) / max(0.1, active_gib)) * 100))))
        vram_fill_pct = 100
        tier, label = "tight", f"Exceeds Host RAM (~{ram_need} GiB)"
    else:
        gpu_pct = 0
        vram_fill_pct = 100
        tier, label = "tight", "Tight VRAM"

    return {
        "tier": tier,
        "label": label,
        "gpu_pct": gpu_pct,
        "vram_fill_pct": vram_fill_pct,
        "need_vram_gib": need_vram,
        "total_vram_gib": round(total_vram, 1),
        "free_vram_gib": round(free_vram, 1),
        "kv_gib": kv_gib,
        "ram_need_gib": ram_need,
        "ram_overflow": ram_overflow,
        "recommended": recommended,
        "effective": eff,
        "cli": build_cli_command(pack["path"], eff, host=host, port=port),
    }


def validate_load_options(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Strictly validate UI load options against allowlists so zero arbitrary CLI flags can be injected."""
    opts = raw if isinstance(raw, dict) else {}
    out: dict[str, Any] = {}

    gpu = str(opts.get("gpu") or "").strip()
    if gpu:
        if not ALLOWED_GPU_RE.match(gpu):
            raise ValueError(f"invalid gpu selector: {gpu!r}")
        out["gpu"] = gpu

    gpu_mode = str(opts.get("gpu_mode") or "").strip().lower()
    if gpu_mode not in ALLOWED_GPU_MODES:
        raise ValueError(f"invalid gpu_mode: {gpu_mode!r}")
    if "," in gpu:
        if not gpu_mode:
            gpu_mode = "peer"
    elif gpu != "all":
        gpu_mode = ""
    if gpu_mode:
        out["gpu_mode"] = gpu_mode

    kv = str(opts.get("kv") or "").strip().lower()
    if kv not in ALLOWED_KV:
        raise ValueError(f"invalid kv format: {kv!r}")
    if kv:
        out["kv"] = kv

    if opts.get("max_context") not in (None, ""):
        mc = opts["max_context"]
        if isinstance(mc, bool) or not isinstance(mc, int) or not (512 <= mc <= 1048576):
            raise ValueError("max_context must be an integer between 512 and 1048576")
        out["max_context"] = mc

    drafter = str(opts.get("drafter") or "").strip().lower()
    if drafter not in ALLOWED_DRAFTERS:
        raise ValueError(f"invalid drafter: {drafter!r}")
    if drafter:
        out["drafter"] = drafter

    if opts.get("spec") not in (None, ""):
        sp = opts["spec"]
        if isinstance(sp, bool) or not isinstance(sp, int) or not (0 <= sp <= 32):
            raise ValueError("spec must be an integer between 0 and 32")
        out["spec"] = sp

    ple_io = str(opts.get("ple_io") or "").strip().lower()
    if ple_io not in ALLOWED_PLE_IO:
        raise ValueError(f"invalid ple_io: {ple_io!r}")
    if ple_io:
        out["ple_io"] = ple_io

    vision = str(opts.get("vision") or "off").strip().lower()
    if vision not in ALLOWED_VISION and not _is_ascii_digits(vision):
        raise ValueError(f"invalid vision mode: {vision!r}")
    out["vision"] = vision

    for key in ("vram_reserve_mib", "peer_reserve_mib"):
        if opts.get(key) not in (None, ""):
            val = opts[key]
            if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 65536):
                raise ValueError(f"{key} must be an integer between 0 and 65536")
            out[key] = val

    alias = str(opts.get("alias") or "").strip()
    if alias:
        if len(alias) > 120 or any(ord(c) < 32 for c in alias):
            raise ValueError("alias must be printable text (max 120 chars)")
        out["alias"] = alias

    return out


def options_to_engine_words(opts: dict[str, Any], pack: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Convert validated load options into (engine_words, server_overrides)."""
    words: list[str] = []
    srv: dict[str, Any] = {
        "gpu": opts.get("gpu") or None,
        "gpu_mode": opts.get("gpu_mode") or None,
        "vision": opts.get("vision") or "off",
        "alias": opts.get("alias") or pack.get("name"),
    }
    if opts.get("kv"):
        words += ["--kv", opts["kv"]]
    if opts.get("max_context"):
        words += ["--max-context", str(opts["max_context"])]
    drafter = opts.get("drafter") or ""
    if drafter == "off":
        # Explicit opt-out: --spec 0 disables embedded drafters
        words += ["--spec", "0"]
    else:
        if drafter and drafter != "auto" and drafter in (pack.get("drafters") or []):
            words += ["--drafter", drafter]
        spec_val = int(opts.get("spec") or 0)
        if spec_val > 0:
            words += ["--spec", str(spec_val)]
    if opts.get("ple_io") and float(pack.get("engram_gib") or 0.0) > 0.0:
        words += ["--ple-io", opts["ple_io"]]
    if "vram_reserve_mib" in opts:
        words += ["--vram-reserve-mib", str(opts["vram_reserve_mib"])]
    if opts.get("peer_reserve_mib") and srv["gpu_mode"] == "peer":
        words += ["--peer-reserve-mib", str(opts["peer_reserve_mib"])]
    return words, srv


def _quote_cli(val: Any) -> str:
    s = re.sub(r"[\x00\r\n]+", "", str(val))
    if os.name == "nt":
        if _SAFE_WIN_TOKEN_RE.match(s):
            return s
        return "'" + s.replace("'", "''") + "'"
    return shlex.quote(s)


def build_cli_command(model_path: str, opts: dict[str, Any], host: str = "127.0.0.1", port: int = 8080) -> str:
    """Format a copy-pasteable `aether serve` CLI command matching the selected UI options."""
    exe = r".\bin\aether.exe" if os.name == "nt" else "./bin/aether"
    parts = [exe, "serve", _quote_cli(model_path)]
    if opts.get("gpu"):
        parts += ["--gpu", _quote_cli(opts["gpu"])]
    if opts.get("gpu_mode"):
        parts += ["--gpu-mode", _quote_cli(opts["gpu_mode"])]
    drafter = str(opts.get("drafter") or "")
    if drafter == "off":
        parts += ["--spec", "0"]
    else:
        if drafter and drafter != "auto":
            parts += ["--drafter", _quote_cli(drafter)]
        spec_val = int(opts.get("spec") or 0)
        if spec_val > 0:
            parts += ["--spec", str(spec_val)]
    if opts.get("kv"):
        parts += ["--kv", _quote_cli(opts["kv"])]
    if opts.get("max_context"):
        parts += ["--max-context", str(int(opts["max_context"]))]
    if opts.get("ple_io"):
        parts += ["--ple-io", _quote_cli(opts["ple_io"])]
    if opts.get("vision") and opts["vision"] != "off":
        parts += ["--vision", _quote_cli(opts["vision"])]
    if opts.get("vram_reserve_mib"):
        parts += ["--vram-reserve-mib", str(int(opts["vram_reserve_mib"]))]
    if opts.get("peer_reserve_mib") and opts.get("gpu_mode") == "peer":
        parts += ["--peer-reserve-mib", str(int(opts["peer_reserve_mib"]))]
    parts += ["--host", _quote_cli(host), "--port", str(int(port))]
    return " ".join(parts)


def scan_library(extra_dirs: list[str] | None = None, *, host: str = "127.0.0.1", port: int = 8080,
                 seed_dirs: list[str] | None = None) -> dict[str, Any]:
    """Scan all configured library folders for .aether files and compute live VRAM fit estimates."""
    state = load_library_state(extra_dirs)
    if not state["folders"] and seed_dirs:
        state = load_library_state(seed_dirs)
    hw = detect_hardware()
    folders = state["folders"]
    recursive = bool(state.get("recursive", True))
    prefs = state.get("model_prefs") or {}

    found: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen_files: set[str] = set()
    visited = 0
    deadline = time.monotonic() + SCAN_BUDGET_S
    truncated = False

    for folder in folders:
        if time.monotonic() >= deadline or visited >= SCAN_MAX_ENTRIES:
            truncated = True
            break
        if not os.path.isdir(folder):
            errors.append({"path": folder, "error": "directory not found"})
            continue
        try:
            walker = os.walk(folder) if recursive else [(folder, [], os.listdir(folder))]
        except OSError as e:
            errors.append({"path": folder, "error": e.strerror or str(e)})
            continue
        depth_base = folder.rstrip(os.sep).count(os.sep)
        for root, dirs, files in walker:
            visited += len(dirs) + len(files)
            if time.monotonic() >= deadline or visited >= SCAN_MAX_ENTRIES:
                truncated = True
                dirs[:] = []
                break
            if recursive:
                depth = root.rstrip(os.sep).count(os.sep) - depth_base
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__", ".venv", "venv", "build")]
                if depth >= 3:
                    dirs[:] = []
            for fname in sorted(files):
                if not fname.lower().endswith(".aether"):
                    continue
                candidate = os.path.join(root, fname)
                if not path_in_allowed_folders(candidate, folders):
                    continue
                full = os.path.realpath(candidate)
                if not full.lower().endswith(".aether"):
                    continue
                fkey = _path_key(full)
                if fkey in seen_files:
                    continue
                seen_files.add(fkey)
                try:
                    pack = inspect_pack(full)
                    raw_saved = prefs.get(full)
                    saved = None
                    if isinstance(raw_saved, dict):
                        try:
                            saved = validate_load_options(raw_saved)
                        except ValueError:
                            saved = None
                    fit = estimate_fit(pack, hw, saved, host=host, port=port)
                    pack["fit"] = fit
                    pack["saved_options"] = saved
                    pack["folder"] = folder
                    found.append(pack)
                except Exception as exc:
                    errors.append({"path": full, "error": str(exc)})

    if truncated:
        errors.append({"path": "library", "error": "scan reached safety limit (narrow your folder to a models directory)"})

    found.sort(key=lambda x: (not x["compatible"], x["name"].lower()))
    return {
        "folders": folders,
        "recursive": recursive,
        "models": found,
        "errors": errors,
        "hardware": hw,
    }


def pick_folder_native() -> str | None:
    """Open a native OS folder picker in a dedicated subprocess so Tk runs safely on its own main thread."""
    if not _PICKER_LOCK.acquire(blocking=False):
        raise RuntimeError("picker_open")
    helper = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    chosen = filedialog.askdirectory(title='Select folder containing .aether models')\n"
        "finally:\n"
        "    root.destroy()\n"
        "if isinstance(chosen, str) and chosen.strip():\n"
        "    sys.stdout.write(chosen.strip())\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", helper],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
    finally:
        _PICKER_LOCK.release()
    if res.returncode != 0:
        err = (res.stderr or "").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"picker exited with code {res.returncode}")
    chosen = (res.stdout or "").strip()
    return chosen or None
