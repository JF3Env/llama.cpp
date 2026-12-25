#!/usr/bin/env python3
"""Cut a Qwen 4 GGUF down to its first layers, to profile the real graph and the real weights on a small GPU.

Usage: uv run --no-project --with numpy --with pyyaml --with requests --with tqdm slice-qwen4.py OUT LAYERS IN [IN...] [--experts N]

Drops the MTP block and shrinks the PLE table: the text it writes is garbage, the kernels and their sizes are real.
With --experts only the first N experts of each layer stay. Then the launches of the experts read less than in the real model.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

PLE_TABLE = "per_layer_token_embd.weight"
PLE_ROWS_PER_HEAD = 4096


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("layers", type=int)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--experts", type=int)
    args = parser.parse_args()
    n_layers = args.layers
    readers = [GGUFReader(path) for path in args.paths]
    fields = readers[0].fields
    arch = fields["general.architecture"].contents()

    n_heads = len(fields[f"{arch}.ple.head_offsets"].contents())
    changed = {
        f"{arch}.block_count": n_layers,
        f"{arch}.nextn_predict_layers": 0,
        f"{arch}.ple.head_offsets": [PLE_ROWS_PER_HEAD * head for head in range(n_heads)],
        f"{arch}.ple.head_vocab_sizes": [PLE_ROWS_PER_HEAD - 3 + head % 3 for head in range(n_heads)],
    }
    for name in ("attention.recurrent_layers", "attention.compress_ratios"):
        changed[f"{arch}.{name}"] = fields[f"{arch}.{name}"].contents()[:n_layers]
    if args.experts:
        changed[f"{arch}.expert_count"] = args.experts

    writer = GGUFWriter(args.out, arch)
    for name, field in fields.items():
        if name.startswith(("GGUF.", "split.")) or name == "general.architecture":
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        writer.add_key_value(name, changed.get(name, field.contents()), value_type, sub_type=sub_type)

    tensors = []
    for tensor in (tensor for reader in readers for tensor in reader.tensors):
        if tensor.name.startswith("blk.") and int(tensor.name.split(".")[1]) >= n_layers:
            continue
        data = tensor.data
        if tensor.name == PLE_TABLE:
            data = data[: PLE_ROWS_PER_HEAD * n_heads]
        elif args.experts and ("_exps." in tensor.name or "ffn_gate_inp." in tensor.name):
            data = data[: args.experts]  # the experts are the outer dimension
        writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, tensor.tensor_type)
        tensors.append(data)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for data in tensors:
        writer.write_tensor_data(data)
    writer.close()


main()
