"""Environment, metadata, disk cache, and local web workbench CLI commands (info, doctor, cache, serve)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from .common import CLIError, _emit, _f, _load

_KNOWN_CACHE_SUBDIRS: tuple[str, ...] = ("resid_norms", "corpus")


def _cmd_info(args: argparse.Namespace) -> int:
    from assay.core.registry import FAMILIES, FAMILY_ALIASES
    from assay.core.testing import TINY_FAMILIES, tiny_model

    if args.list_families:
        rows = [
            {
                "name": name,
                "gated": spec.gated,
                "conv1d": spec.conv1d,
                "parallel_residual": spec.parallel_residual,
                "post_mlp_norm_attr": spec.post_mlp_norm_attr,
                "down_attr": spec.down_attr,
                "up_attr": spec.up_attr,
                "gate_attr": spec.gate_attr,
                "tiny_supported": name in TINY_FAMILIES,
            }
            for name, spec in sorted(FAMILIES.items())
        ]
        payload = {"kind": "info", "families": rows, "aliases": dict(sorted(FAMILY_ALIASES.items()))}
        lines = [f"Registered assay model families ({len(rows)}; {len(TINY_FAMILIES)} offline tiny fixtures):"]
        for r in rows:
            flags = [
                "gated" if r["gated"] else "non-gated",
                "conv1d" if r["conv1d"] else "linear",
                "post-mlp-norm" if r["post_mlp_norm_attr"] else "plain-mlp",
                "tiny" if r["tiny_supported"] else "no-tiny",
            ]
            lines.append(f"  {r['name']:<10} down={r['down_attr']:<13} ({', '.join(flags)})")
        _emit(args, payload, "\n".join(lines))
        return 0

    if args.tiny:
        fam = "qwen3"
        if args.family is not None:
            fam = FAMILY_ALIASES.get(args.family.lower(), args.family.lower())
            if fam not in TINY_FAMILIES:
                raise CLIError(f"unknown tiny family {args.family!r}; available tiny families: {list(TINY_FAMILIES)}")
        h = tiny_model(fam, n_layers=4, d_model=64, d_mlp=256)
    else:
        h = _load(args)

    summary = h.summary()
    sp = h.adapter.spec
    payload = {
        "kind": "info",
        **summary,
        "layers_path": h.adapter.layers_path,
        "mlp_attr": sp.mlp_attr,
        "down_attr": sp.down_attr,
        "up_attr": sp.up_attr,
        "gate_attr": sp.gate_attr,
        "post_mlp_norm_attr": sp.post_mlp_norm_attr,
        "conv1d": sp.conv1d,
        "logit_softcap": h.adapter.logit_softcap,
        "down_proj_has_bias": h.adapter.b_down(0) is not None,
        "registered_families": sorted(FAMILIES),
        "tiny_families": list(TINY_FAMILIES),
    }
    lines = [
        f"Model info: {summary['name']} ({summary['family']}, {summary['dtype']} on {summary['device']})",
        f"  shape:      {summary['n_layers']} layers, d_model={summary['d_model']}, d_mlp={summary['d_mlp']}, "
        f"vocab={summary['vocab_size']}",
        f"  parameters: {summary['n_params']:,} ({summary['ram_mb']:.2f} MiB)",
        f"  MLP:        gated={summary['gated']}, conv1d={sp.conv1d}, down_attr={sp.down_attr}, "
        f"has_bias={payload['down_proj_has_bias']}, post_mlp_norm={summary['has_post_mlp_norm']}",
        f"  residual:   parallel={summary['parallel_residual']}, tied_embeddings={summary['tied_embeddings']}, "
        f"loop_steps={summary['loop_steps']}, softcap={payload['logit_softcap']}",
        f"  adapter:    layers={h.adapter.layers_path}",
    ]
    _emit(args, payload, "\n".join(lines))
    return 0


def _pkg_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cmd_doctor(args: argparse.Namespace) -> int:
    import platform

    import torch

    from assay import __version__
    from assay.core.model import default_hf_home, default_hub_cache
    from assay.core.norms import cache_dir
    from assay.core.ram import available_gb, cgroup_limit_gb, host_total_gb, ram_gb
    from assay.core.registry import FAMILIES
    from assay.core.testing import TINY_FAMILIES

    required = ("torch", "transformers", "numpy", "safetensors", "huggingface_hub")
    deps = {pkg: _pkg_version(pkg) for pkg in required}
    cdir = cache_dir()
    hcache = Path(default_hub_cache())
    ram = {
        "budget_gb": ram_gb(),
        "host_total_gb": host_total_gb(),
        "available_gb": available_gb(),
        "cgroup_limit_gb": cgroup_limit_gb(),
    }
    env_vars = {
        k: os.environ.get(k)
        for k in (
            "ASSAY_CACHE_DIR",
            "ASSAY_HF_HOME",
            "ASSAY_RAM_GB",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    }
    ok = all(deps[k] is not None for k in required)
    cuda_available = bool(torch.cuda.is_available())
    py_ver = platform.python_version()
    plat = platform.platform()
    offline_env = {
        "HF_HUB_OFFLINE": env_vars["HF_HUB_OFFLINE"],
        "TRANSFORMERS_OFFLINE": env_vars["TRANSFORMERS_OFFLINE"],
    }
    payload = {
        "kind": "doctor",
        "ok": ok,
        "version": __version__,
        "assay_version": __version__,
        "python": py_ver,
        "python_version": py_ver,
        "platform": plat,
        "torch": deps["torch"],
        "transformers": deps["transformers"],
        "cuda_available": cuda_available,
        "torch_cuda_available": cuda_available,
        "ram_gb": ram["budget_gb"],
        "offline_env": offline_env,
        "cache_dir": str(cdir),
        "families_count": len(FAMILIES),
        "dependencies": deps,
        "ram": ram,
        "cache": {
            "assay_cache_dir": str(cdir),
            "assay_cache_exists": cdir.is_dir(),
            "hf_home": default_hf_home(),
            "hf_hub_cache": str(hcache),
            "hf_hub_cache_exists": hcache.is_dir(),
        },
        "families": {
            "count": len(FAMILIES),
            "registered": sorted(FAMILIES),
            "tiny_count": len(TINY_FAMILIES),
            "tiny": list(TINY_FAMILIES),
        },
        "env": env_vars,
    }
    dep_s = ", ".join(f"{k}={v or 'MISSING'}" for k, v in deps.items())
    lines = [
        f"Assay doctor: {'OK' if ok else 'ISSUES FOUND'} (assay {__version__}, Python {platform.python_version()})",
        f"  platform:     {platform.platform()}",
        f"  dependencies: {dep_s}",
        f"  cuda:         {'available' if payload['torch_cuda_available'] else 'unavailable (CPU mode)'}",
        f"  RAM:          budget {ram['budget_gb']:.2f} GB "
        f"(total {_f(ram['host_total_gb'], '.2f')} GB, available {_f(ram['available_gb'], '.2f')} GB)",
        f"  cache dir:    {cdir} ({'exists' if cdir.is_dir() else 'not created yet'})",
        f"  HF hub cache: {hcache} ({'exists' if hcache.is_dir() else 'not created yet'})",
        f"  families:     {len(FAMILIES)} registered ({len(TINY_FAMILIES)} offline tiny fixtures)",
    ]
    _emit(args, payload, "\n".join(lines))
    return 0 if ok else 1


def _is_link_or_junction(p: Path) -> bool:
    if p.is_symlink():
        return True
    is_junc = getattr(p, "is_junction", None)
    if callable(is_junc):
        try:
            if is_junc():
                return True
        except OSError:
            pass
    if os.name == "nt":
        try:
            st = os.lstat(p)
            return bool(getattr(st, "st_file_attributes", 0) & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
        except OSError:
            return False
    return False


def _cache_inventory(root: Path) -> dict[str, Any]:
    if not root.exists() or not root.is_dir() or _is_link_or_junction(root):
        return {
            "cache_dir": str(root),
            "exists": root.is_dir() and not _is_link_or_junction(root),
            "n_files": 0,
            "total_bytes": 0,
            "total_mb": 0.0,
            "subdirs": {},
        }
    resolved = root.resolve()
    n_files = 0
    total_bytes = 0
    subdirs: dict[str, dict[str, int]] = {}
    for bucket in _KNOWN_CACHE_SUBDIRS:
        sub_root = resolved / bucket
        if not sub_root.exists() or not sub_root.is_dir() or _is_link_or_junction(sub_root):
            continue
        sub_resolved = sub_root.resolve()
        if not sub_resolved.is_relative_to(resolved):
            continue
        for dirpath, dirnames, filenames in os.walk(sub_resolved, topdown=True, followlinks=False):
            dp = Path(dirpath)
            if not dp.resolve().is_relative_to(sub_resolved):
                dirnames[:] = []
                continue
            dirnames[:] = [dn for dn in dirnames if not _is_link_or_junction(dp / dn)]
            for fn in filenames:
                fp = dp / fn
                if _is_link_or_junction(fp):
                    continue
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                n_files += 1
                total_bytes += sz
                b = subdirs.setdefault(bucket, {"n_files": 0, "bytes": 0})
                b["n_files"] += 1
                b["bytes"] += sz
    return {
        "cache_dir": str(resolved),
        "exists": True,
        "n_files": n_files,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024.0 * 1024.0),
        "subdirs": dict(sorted(subdirs.items())),
    }


def _cmd_cache(args: argparse.Namespace) -> int:
    from assay.core.norms import cache_dir

    raw_root = cache_dir()
    if args.subaction == "status":
        inv = _cache_inventory(raw_root)
        payload = {"kind": "cache_status", **inv}
        lines = [
            f"Assay cache: {inv['cache_dir']} ({'exists' if inv['exists'] else 'empty / not created'})",
            f"  files: {inv['n_files']}  size: {inv['total_mb']:.3f} MiB ({inv['total_bytes']:,} bytes)",
        ]
        for sub_name, stats in inv["subdirs"].items():
            lines.append(f"  {sub_name:<16} {stats['n_files']} file(s), {stats['bytes']:,} bytes")
        _emit(args, payload, "\n".join(lines))
        return 0

    if not args.yes:
        raise CLIError("refusing to clear assay cache without --yes")
    if _is_link_or_junction(raw_root):
        raise CLIError(f"refusing to clear symlink/junction cache_dir: {raw_root}")
    resolved = raw_root.resolve()
    home = Path.home().resolve()
    if resolved == resolved.parent or resolved == home:
        raise CLIError(f"refusing to clear unsafe cache_dir path: {resolved}")

    targets: list[tuple[str, Path]] = []
    if resolved.exists() and resolved.is_dir():
        for name in _KNOWN_CACHE_SUBDIRS:
            sub_root = resolved / name
            if _is_link_or_junction(sub_root):
                raise CLIError(f"refusing to clear symlink/junction cache subdirectory: {sub_root}")
            if not sub_root.exists() or not sub_root.is_dir():
                continue
            sub_resolved = sub_root.resolve()
            if not sub_resolved.is_relative_to(resolved):
                raise CLIError(f"refusing to clear cache subdirectory outside cache_dir: {sub_root}")
            for dirpath, dirnames, filenames in os.walk(sub_resolved, topdown=True, followlinks=False):
                dp = Path(dirpath)
                if not dp.resolve().is_relative_to(sub_resolved):
                    raise CLIError(f"refusing to clear cache path outside cache_dir: {dp}")
                for dn in dirnames:
                    sub_p = dp / dn
                    if _is_link_or_junction(sub_p):
                        raise CLIError(f"refusing to clear cache containing symlink/junction: {sub_p}")
                    if not sub_p.resolve().is_relative_to(sub_resolved):
                        raise CLIError(f"refusing to clear cache directory outside cache_dir: {sub_p}")
                for fn in filenames:
                    fp = dp / fn
                    if _is_link_or_junction(fp):
                        raise CLIError(f"refusing to clear cache containing symlink/junction: {fp}")
                    if not fp.resolve().is_relative_to(sub_resolved):
                        raise CLIError(f"refusing to clear cache file outside cache_dir: {fp}")
            targets.append((name, sub_resolved))

    removed_files = 0
    removed_dirs = 0
    removed_bytes = 0
    cleared_subdirs: list[str] = []
    for name, sub_resolved in targets:
        for dirpath, dirnames, filenames in os.walk(sub_resolved, topdown=False, followlinks=False):
            dp = Path(dirpath)
            for fn in filenames:
                fp = dp / fn
                try:
                    removed_bytes += fp.stat().st_size
                except OSError:
                    pass
                fp.unlink()
                removed_files += 1
            for dn in dirnames:
                (dp / dn).rmdir()
                removed_dirs += 1
        sub_resolved.rmdir()
        removed_dirs += 1
        cleared_subdirs.append(name)
    payload = {
        "kind": "cache_clear",
        "cache_dir": str(resolved),
        "cleared": True,
        "cleared_subdirs": cleared_subdirs,
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "removed_bytes": removed_bytes,
    }
    text = (
        f"Cleared assay cache {resolved}: removed {removed_files} file(s), {removed_dirs} subdir(s) "
        f"({removed_bytes:,} bytes)."
    )
    _emit(args, payload, text)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from assay.web.server import LOOPBACK_HOSTS, load_preload, serve

    if args.host not in LOOPBACK_HOSTS:
        raise CLIError(
            f"--host {args.host!r} is refused: the workbench is local only "
            f"({', '.join(LOOPBACK_HOSTS)}) and is never exposed to a network"
        )
    preload = []
    for path in args.preload or []:
        try:
            preload.append(load_preload(path))
        except (OSError, ValueError) as e:
            raise CLIError(f"--preload {path}: {e}") from None
    return serve(
        args.host,
        args.port,
        preload=preload,
        open_browser=not args.no_browser,
        trust_remote_code=args.trust_remote_code,
        allow_pickle=args.allow_pickle,
    )
