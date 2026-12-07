#!/usr/bin/env python3
"""Stream the pinned Inkling checkpoint to llama-quantize without a materialized BF16 model."""
import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "gguf-py"), str(ROOT)]
try:
    import hot_cold_moe
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hot_cold_moe
import gguf
import torch
from conversion.inkling2 import Inkling2Model

REVISION = "e4853745aa9cb4587e8959d3c80b92e1bef99a4a"
REPO = "benthecarman/Inkling-2-Small-abliterated"
STOCK_IMATRIX = "7e7897f261bbf80526484e41aa1e1d3627ddb1fdbb7f0e9f099b03b0852d4810"
# The routed down projections' types, the first three layers' (Q3_K_M gives them more bits) and the rest. Four cards split
# an expert's hidden width of 2,304, the down projection's K: in K-quant blocks of 256 that is 512/512/512/768 and every
# layer waits for the card with 768, in blocks of 32 it is 576 each.
EXPERT_DOWN = {
    "k-quant": (),
    "iq4_nl": (r"blk\.[0-2]\.ffn_down_exps=q5_0", "ffn_down_exps=iq4_nl"),
    "q4_0": (r"blk\.[0-2]\.ffn_down_exps=q5_0", "ffn_down_exps=q4_0"),
    "q4_1": (r"blk\.[0-2]\.ffn_down_exps=q5_1", "ffn_down_exps=q4_1"),
}


def file_checksum(path, git_blob=False):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode()) if git_blob else hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(source):
    manifest = Path(__file__).with_name("abliterated-e4853745.checksums")

    def verify(line):
        expected, size, name = line.split(" ", 2)
        path = source / name
        if path.stat().st_size != int(size):
            raise ValueError(f"wrong source length: {path}")
        if file_checksum(path, git_blob=len(expected) == 40) != expected:
            raise ValueError(f"source checksum mismatch: {path}")
        return name

    with ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(verify, manifest.read_text().splitlines()):
            print(f"verified {name}", file=sys.stderr, flush=True)


def check_imatrix(path, tensors):
    matrix = gguf.GGUFReader(path)
    entries = {entry.name: entry for entry in matrix.tensors}
    unobserved = 0
    for name, info in tensors.items():
        if not name.endswith((".ffn_gate_up_exps.weight", ".ffn_down_exps.weight",
                              ".ffn_gate_up_exps_cold.weight", ".ffn_down_exps_cold.weight")):
            continue
        experts, _, width = info.shape
        sums = entries.get(name + ".in_sum2")
        counts = entries.get(name + ".counts")
        if sums is None or tuple(sums.shape) != (width, experts):
            raise ValueError(f"missing or incompatible expert importance weights for {name}")
        if counts is None or counts.data.size != experts or (counts.data < 0).any():
            raise ValueError(f"invalid calibration counts for {name}")
        unobserved += int((counts.data == 0).sum())
    return unobserved


def write_descriptors(writer, path):
    writer.write_header_to_file(path)
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    handle, = writer.fout
    tensors, = writer.tensors
    align = writer.data_alignment
    weights_size = sum(writer.ggml_pad(info.nbytes, align) for info in tensors.values())
    handle.truncate(writer.ggml_pad(handle.tell(), align) + weights_size)
    writer.close()


def stream_quantize(command, tensors, producer_workers=1):
    pending = dict(tensors)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as process:
        try:
            for line in process.stdout:
                if not line.startswith(b"LLAMA_TENSOR\t"):
                    sys.stderr.buffer.write(line)
                    continue
                name = line.rstrip(b"\r\n").split(b"\t", 1)[1].decode()
                info = pending.pop(name)
                if info.tensor is None or info.tensor.nbytes != info.nbytes:
                    raise ValueError(f"missing tensor data for {name}")
                if isinstance(info.tensor, gguf.LazyChunkedTensor) and producer_workers > 1:
                    info.tensor.tofile(process.stdin, workers=producer_workers)
                else:
                    info.tensor.tofile(process.stdin)
                info.tensor = None
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"llama-quantize exited with status {process.returncode}")
            if pending:
                raise ValueError(f"quantizer did not request {len(pending)} tensors")
        finally:
            if process.poll() is None:
                process.kill()


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="snapshot directory, including all 24 pinned safetensors shards")
    parser.add_argument("output", type=Path, help="new Q3_K_M GGUF path")
    parser.add_argument("--quantizer", required=True, type=Path, help="this fork's llama-quantize executable")
    parser.add_argument("--imatrix", required=True, type=Path)
    parser.add_argument("--calibration", required=True, help="use stock-bartowski or describe the derivative model and calibration corpus")
    parser.add_argument("--threads", type=int, default=0, help="native quantizer threads")
    parser.add_argument("--producer-workers", type=int, default=1,
                        help="number of packed expert row chunks to prepare concurrently (default: 1)")
    parser.add_argument("--buffer-mib", type=int, default=256, help="maximum native row-slab workspace in MiB")
    parser.add_argument("--expert-down", choices=EXPERT_DOWN, default="k-quant",
                        help="routed down projections in Q3_K_M's Q5_K/Q4_K (k-quant, the default), which four cards "
                             "split 512/512/512/768, or in blocks of 32, which they split evenly; README.md gives "
                             "each one's quality, size and KV pool cost")
    parser.add_argument("--hot-cold", choices=("none",) + tuple(hot_cold_moe.HOT_COLD_PRESETS),
                        nargs="?", const="option-a", default="none",
                        help="split middle-layer experts into a W4 hot bank and a W3 cold bank and fold the "
                             "permutation into the router; bare --hot-cold enables option-a "
                             "(default: none, single 384-expert banks)")
    parser.add_argument("--e-hot", type=int, default=hot_cold_moe.DEFAULT_E_HOT,
                        help="number of hot experts per middle layer (default: %(default)s)")
    parser.add_argument("--boundary-layers", default=",".join(str(i) for i in hot_cold_moe.DEFAULT_BOUNDARY_LAYERS),
                        help="comma-separated layer indices kept as single 384-expert W4 banks (default: %(default)s)")
    parser.add_argument("--ep-ranks", type=int, default=hot_cold_moe.DEFAULT_EP_RANKS,
                        help="number of EP ranks to balance contiguous expert chunks across (default: %(default)s)")
    parser.add_argument("--route-hist", type=Path, default=None,
                        help="route_histogram.py JSON artifact to source per-layer expert hit counts from "
                             "(default: read them from the imatrix)")
    parser.add_argument("--cold-fwht64", action="store_true",
                        help="apply Block-64 Sylvester FWHT (H_64 = S_64/8) to cold expert banks and their imatrix")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.output.exists() or args.threads < 0 or args.buffer_mib <= 0 or args.producer_workers < 1:
        parser.error("output must be a new file, threads nonnegative and buffer size and producer worker count positive")
    hot_cold = args.hot_cold != "none"
    if args.route_hist is not None and not hot_cold:
        print("warning: --route-hist is ignored unless --hot-cold is set", file=sys.stderr)
    if args.cold_fwht64 and not hot_cold:
        parser.error("--cold-fwht64 requires --hot-cold")
    try:
        boundary_layers = hot_cold_moe.parse_boundary_layers(args.boundary_layers)
    except ValueError as exc:
        parser.error(str(exc))
    if hot_cold and args.e_hot <= 0:
        parser.error("--e-hot must be positive")
    if hot_cold and args.ep_ranks < 1:
        parser.error("--ep-ranks must be >= 1")
    digest = file_checksum(args.imatrix)
    if (args.calibration == "stock-bartowski") != (digest == STOCK_IMATRIX):
        parser.error("the stock-bartowski label requires the pinned matrix and that matrix requires its stock label")

    verify_source(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < 265 * (1 << 30):
        parser.error("the output filesystem needs at least 265 GiB free")
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".inkling-pack-") as tmp, torch.inference_mode():
        descriptor = Path(tmp) / "descriptors.gguf"
        pack = Path(tmp) / "packed.gguf"
        model = Inkling2Model(args.source, gguf.LlamaFileType.MOSTLY_BF16, descriptor)
        model.prepare_tensors()
        hot_cold_plan = None
        quant_imatrix = args.imatrix
        if hot_cold:
            n_layers = model.block_count
            n_experts = int(model.hparams.get("n_routed_experts", hot_cold_moe.N_EXPERTS))
            counts = hot_cold_moe.load_expert_route_counts(args.imatrix, route_hist_path=args.route_hist,
                                                           n_layers=n_layers, n_experts=n_experts)
            boundary = set(boundary_layers)
            if any(b >= n_layers for b in boundary):
                parser.error(f"boundary layer out of range for {n_layers} layers: {sorted(boundary)}")
            perms, coverage, ratios = {}, [], []
            for il in range(n_layers):
                if il in boundary:
                    continue
                perm, cov, ratio = hot_cold_moe.plan_hot_cold_permutation(counts[il], e_hot=args.e_hot,
                                                                          ep_ranks=args.ep_ranks)
                perms[il] = perm
                coverage.append(cov)
                ratios.append(ratio)
            hot_cold_moe.apply_hot_cold_split(model.gguf_writer.tensors[0], perms, args.e_hot, n_experts,
                                              cold_fwht64=args.cold_fwht64)
            quant_imatrix = Path(tmp) / "imatrix-hot-cold.gguf"
            hot_cold_moe.build_permuted_imatrix(args.imatrix, quant_imatrix, perms, args.e_hot, boundary_layers,
                                                n_layers=n_layers, n_experts=n_experts,
                                                cold_fwht64=args.cold_fwht64)
            hot_cold_plan = (perms, boundary_layers)
            print(f"hot/cold: {sum(coverage) / len(coverage):.4f} mean hot route coverage over {len(coverage)} "
                  f"middle layers (min {min(coverage):.4f}), max rank balance ratio {max(ratios):.4f}",
                  file=sys.stderr, flush=True)
        model.prepare_metadata(vocab_only=False)
        writer = model.gguf_writer
        tensors, = writer.tensors
        unobserved = check_imatrix(quant_imatrix, tensors)
        print(f"Expert matrix rows using unit importance: {unobserved}", file=sys.stderr, flush=True)
        writer.add_uint32("quantize.imatrix.unobserved_expert_rows", unobserved)
        writer.add_string(gguf.Keys.General.SOURCE_REPO_URL, f"https://huggingface.co/{REPO}/tree/{REVISION}")
        writer.add_string("quantize.imatrix.source", args.calibration)
        writer.add_string("quantize.imatrix.sha256", digest)
        if hot_cold_plan is not None:
            perms, boundary = hot_cold_plan
            writer.add_uint32("inkling2.moe.hot_cold.e_hot", args.e_hot)
            writer.add_key_value("inkling2.moe.hot_cold.boundary_layers", [int(b) for b in boundary],
                                 gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
            writer.add_string("inkling2.moe.hot_cold.permutation_sha256",
                              hot_cold_moe.permutation_digest(perms, args.e_hot, boundary, args.ep_ranks))
            if args.cold_fwht64:
                writer.add_bool("inkling2.moe.hot_cold.cold_fwht64", True)
        write_descriptors(writer, descriptor)
        if hot_cold:
            patterns = hot_cold_moe.hot_cold_tensor_overrides(args.hot_cold, expert_down=args.expert_down,
                                                              boundary_layers=boundary_layers, n_layers=n_layers)
        else:
            patterns = EXPERT_DOWN[args.expert_down]
        overrides = [arg for pattern in patterns for arg in ("--tensor-type", pattern)]
        command = [str(args.quantizer.resolve()), "--tensor-stdin", "--imatrix", str(quant_imatrix), *overrides,
                   "--max-buffer-size", str(args.buffer_mib), str(descriptor), str(pack), "Q3_K_M", str(args.threads)]
        stream_quantize(command, tensors, args.producer_workers)
        os.link(pack, args.output)


if __name__ == "__main__":
    main()
