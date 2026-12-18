#!/usr/bin/env python3
"""Attach Dual-PLE Q8_0 table (`dual_ple/table`) and SwiGLU aligner (`dual_ple/aligner`) to a single-file .basalt pack.

Supports both CLI flags (--model, --graft-gguf, --aligner, --undo-dir) and an interactive terminal UI
when arguments are omitted, so anyone can run `python pack_dual_ple.py` regardless of username/paths.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

TABLE_SECTION = "dual_ple/table"
ALIGNER_SECTION = "dual_ple/aligner"

Q38_MULT = [23703573157769, 20109073645365, 8052911324071]
Q38_OFFSETS = [
    0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
    160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275,
]
Q38_VOCAB_SIZES = [
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
    20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
]
Q38_ROWS = 320001536
Q38_ROW_BYTES = 136
Q38_HEAD_DIM = 128
Q38_N_HEADS = 16
Q38_EOS_ID = 248044

DPS2_MAGIC = 0x32535044
DPS2_EXPECTED_BYTES = 16 + (2048 * 2048 + 2048 + 4096 * 2048 + 4096 + 4096 * 2048 + 4096 + 2048 * 4096) * 4

COPY_CHUNK = 64 << 20


def die(msg: str) -> None:
    raise SystemExit(f"[ERROR] dual_ple_attach: {msg}")


def _clean_path(raw: str) -> Path:
    return Path(os.path.expanduser(raw.strip().strip('"').strip("'"))).resolve()


def _import_model_file(basalt_root: str | None = None):
    candidates = []
    if basalt_root:
        p = _clean_path(basalt_root)
        candidates.extend([p / "tools", p])
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[1],
        here.parents[2] / "tools",
        Path.cwd() / "tools",
        Path.cwd(),
    ])
    for c in candidates:
        if (c / "model_file.py").is_file():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            from model_file import ModelFile, append_section
            return ModelFile, append_section
    return None, None


def _discover_files(exts: tuple[str, ...]) -> list[Path]:
    roots = [Path.cwd(), Path(__file__).resolve().parent]
    seen: set[Path] = set()
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for depth_glob in ("*", "*/*"):
            for p in root.glob(depth_glob):
                if p.is_file() and p.name.lower().endswith(exts):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
                        if len(found) >= 20:
                            return found
    return found


def _prompt_path(title: str, exts: tuple[str, ...], default: Path | None = None) -> Path:
    print(f"\n--- {title} ---")
    cands = _discover_files(exts)
    for idx, p in enumerate(cands, 1):
        try:
            sz_gb = p.stat().st_size / (1024 ** 3)
            sz_str = f"{sz_gb:.2f} GiB" if sz_gb >= 0.5 else f"{p.stat().st_size / (1024 ** 2):.1f} MiB"
        except OSError:
            sz_str = "?"
        print(f"  [{idx:2d}] {p} ({sz_str})")
    hint = f" (Enter = {default})" if default else ""
    prompt_msg = (
        f"Select number [1-{len(cands)}] or paste full path{hint}: "
        if cands
        else f"Enter full path{hint}: "
    )
    while True:
        raw = input(prompt_msg).strip()
        if not raw:
            if default is not None:
                return default
            print("  ! Please enter a valid path.")
            continue
        if cands and raw.isdigit() and 1 <= int(raw) <= len(cands):
            return cands[int(raw) - 1]
        p = _clean_path(raw)
        if p.is_file():
            return p
        print(f"  ! File not found: {p}")


def _prompt_float(label: str, default: float) -> float:
    raw = input(f"{label} [default {default}]: ").strip()
    if not raw:
        return default
    return float(raw)


@contextlib.contextmanager
def staged_file(folder: Path, prefix: str):
    f = tempfile.NamedTemporaryFile(dir=folder, prefix=prefix, suffix=".bin", delete=False)
    try:
        yield f
    finally:
        f.close()
        Path(f.name).unlink(missing_ok=True)


def locate_graft_table(gguf_path: Path) -> tuple[int, int]:
    from gguf import GGUFReader

    reader = GGUFReader(str(gguf_path), "r")
    t = next((x for x in reader.tensors if x.name == "per_layer_token_embd.weight"), None)
    if t is None:
        die(f"{gguf_path}: missing per_layer_token_embd.weight")
    if t.tensor_type.name != "Q8_0":
        die(f"{gguf_path}: expected Q8_0 per_layer_token_embd.weight, got {t.tensor_type.name}")
    data_offset = int(t.data_offset)
    n_bytes = int(t.n_bytes)
    expected = Q38_ROWS * Q38_ROW_BYTES
    if n_bytes != expected:
        die(f"{gguf_path}: unexpected table size {n_bytes} != {expected}")
    return data_offset, n_bytes


def validate_aligner(path: Path) -> None:
    if not path.is_file():
        die(f"missing aligner: {path}")
    size = path.stat().st_size
    if size == DPS2_EXPECTED_BYTES:
        with open(path, "rb") as f:
            magic, in_d, hid_d, out_d = struct.unpack("<4I", f.read(16))
        if (magic, in_d, hid_d, out_d) == (DPS2_MAGIC, 2048, 4096, 2048):
            return
        die(f"{path}: invalid DPS2 header {(hex(magic), in_d, hid_d, out_d)}")
    # Try safetensors format
    if size < 16:
        die(f"{path}: file too small ({size} bytes)")
    with open(path, "rb") as f:
        st_hlen = struct.unpack("<Q", f.read(8))[0]
        if st_hlen == 0 or st_hlen > (16 << 20) or 8 + st_hlen > size:
            die(f"{path}: invalid DPS2 size ({size}) and invalid safetensors header len ({st_hlen})")
        hdr = json.loads(f.read(st_hlen).decode("utf-8"))
    expected = {
        "W_skip": [2048, 2048],
        "b_skip": [2048],
        "W_gate": [4096, 2048],
        "b_gate": [4096],
        "W_up": [4096, 2048],
        "b_up": [4096],
        "W_down": [2048, 4096],
    }
    for name, shape in expected.items():
        if name not in hdr:
            die(f"{path}: missing safetensors tensor '{name}'")
        info = hdr[name]
        if info.get("shape") != shape:
            die(f"{path}: tensor '{name}' shape {info.get('shape')} != {shape}")
        if info.get("dtype") not in ("F32", "BF16"):
            die(f"{path}: tensor '{name}' unsupported dtype {info.get('dtype')} (expected F32 or BF16)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach Dual-PLE table & SwiGLU aligner to a .basalt pack")
    ap.add_argument("--model", help="Target single-file .basalt pack")
    ap.add_argument("--graft-gguf", help="Source Q8_0 graft GGUF shard (qwen4-ple-graft-00002-of-00002.gguf)")
    ap.add_argument("--aligner", help="DPS2 SwiGLU-4096 aligner .bin file (dual_ple_swiglu_15m_v3_s100.bin)")
    ap.add_argument("--undo-dir", help="Directory for append_section undo state")
    ap.add_argument("--basalt-root", help="Path to basalt repo root (if script is run outside tools/convert/)")
    ap.add_argument("--alpha-v", type=float, default=None)
    ap.add_argument("--cos-min", type=float, default=None)
    args = ap.parse_args()

    interactive = not (args.model and args.graft_gguf and args.aligner)
    if interactive:
        print("=" * 64)
        print("  Qwen4-35B-A3B Dual-PLE -> .basalt Packer (Interactive UI)")
        print("=" * 64)

    ModelFile, append_section = _import_model_file(args.basalt_root)
    while ModelFile is None:
        if not interactive:
            die("could not find basalt's tools/model_file.py; pass --basalt-root /path/to/basalt")
        broot = input("\nPath to basalt repo root (containing tools/model_file.py): ").strip()
        ModelFile, append_section = _import_model_file(broot)
        if ModelFile is None:
            print("  ! tools/model_file.py not found under that path.")

    pack = _clean_path(args.model) if args.model else _prompt_path("1. Target .basalt model file", (".basalt",))
    graft_gguf = _clean_path(args.graft_gguf) if args.graft_gguf else _prompt_path(
        "2. Qwen3.8 Q8_0 PLE graft GGUF (qwen4-ple-graft-00002-of-00002.gguf)", (".gguf",)
    )
    aligner = _clean_path(args.aligner) if args.aligner else _prompt_path(
        "3. SwiGLU-4096 aligner (.bin or .safetensors)", (".bin", ".safetensors")
    )

    if args.undo_dir:
        undo_root = _clean_path(args.undo_dir)
    else:
        def_undo = pack.parent / "undo_dual_ple"
        if interactive:
            u_in = input(f"\n4. Undo backup directory [default {def_undo}]: ").strip()
            undo_root = _clean_path(u_in) if u_in else def_undo
        else:
            undo_root = def_undo

    alpha_v = args.alpha_v if args.alpha_v is not None else (_prompt_float("5. alpha_v", 0.75) if interactive else 0.75)
    cos_min = args.cos_min if args.cos_min is not None else (_prompt_float("6. cos_min", 0.35) if interactive else 0.35)

    if interactive:
        print("\n--- Summary ---")
        print(f"  Model      : {pack}")
        print(f"  Graft GGUF : {graft_gguf}")
        print(f"  Aligner    : {aligner}")
        print(f"  Undo Dir   : {undo_root}")
        print(f"  alpha_v    : {alpha_v} | cos_min: {cos_min}")
        confirm = input("\nProceed with packing? [Y/n]: ").strip().lower()
        if confirm and confirm not in ("y", "yes", "e", "evet"):
            print("Aborted.")
            return

    if not pack.is_file():
        die(f"missing model: {pack}")
    if not graft_gguf.is_file():
        die(f"missing graft gguf: {graft_gguf}")
    validate_aligner(aligner)

    m = ModelFile(str(pack))
    if len(m.parts) > 1:
        die(f"{pack}: multi-part packs are not supported; join first")
    if TABLE_SECTION in m.names() or ALIGNER_SECTION in m.names():
        die(f"{pack}: already has {TABLE_SECTION} or {ALIGNER_SECTION}")

    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack}: not a qwen4exp pack")
    if int(kv.get("qwen4exp.embedding_length", 0)) != 2048:
        die(f"{pack}: expected embedding_length=2048, got {kv.get('qwen4exp.embedding_length')}")

    print("\nLocating Q8_0 table in graft GGUF...", flush=True)
    data_offset, table_bytes = locate_graft_table(graft_gguf)

    print(f"Appending '{TABLE_SECTION}' ({table_bytes / (1024**3):.2f} GiB)...", flush=True)
    with staged_file(pack.parent, ".dual_ple_table-") as tmp:
        left = table_bytes
        with open(graft_gguf, "rb") as src:
            src.seek(data_offset)
            while left > 0:
                chunk = src.read(min(COPY_CHUNK, left))
                if not chunk:
                    die(f"{graft_gguf}: unexpected EOF while reading table")
                tmp.write(chunk)
                left -= len(chunk)
        tmp.flush()
        tmp.close()
        meta_bytes_1 = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        append_section(str(pack), TABLE_SECTION, tmp.name, meta_bytes_1, str(undo_root / "step1_table"))

    print(f"Appending '{ALIGNER_SECTION}' and updating meta.dual_ple...", flush=True)
    meta["dual_ple"] = {
        "fmt": 2,
        "n_rows": Q38_ROWS,
        "row_bytes": Q38_ROW_BYTES,
        "head_dim": Q38_HEAD_DIM,
        "n_heads": Q38_N_HEADS,
        "eos_token_id": Q38_EOS_ID,
        "alpha_v": float(alpha_v),
        "cos_min": float(cos_min),
        "wv_cos_gate": True,
        "mult": Q38_MULT,
        "offsets": Q38_OFFSETS,
        "vocab_sizes": Q38_VOCAB_SIZES,
    }
    meta_bytes_2 = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    append_section(str(pack), ALIGNER_SECTION, str(aligner), meta_bytes_2, str(undo_root / "step2_aligner"))

    print("Verifying section hashes...", flush=True)
    m2 = ModelFile(str(pack))
    if not m2.verify(TABLE_SECTION) or not m2.verify(ALIGNER_SECTION) or not m2.verify("meta"):
        die(f"{pack}: verification failed after append_section")
    print(f"Done: {pack} ({pack.stat().st_size} bytes, {len(m2.names())} sections)", flush=True)


if __name__ == "__main__":
    main()
