#!/usr/bin/env python3
"""Cut a Qwen 4 GGUF down to its first layers, to profile the real graph and the real weights on a small GPU.

Usage: uv run --no-project --with numpy --with pyyaml --with requests --with tqdm slice-qwen4.py OUT LAYERS IN [IN...]

Drops the MTP block and shrinks the PLE table: the text it writes is garbage, the kernels and their sizes are real.
"""
import sys

sys.path.insert(0, "/projects/llama.cpp/gguf-py")
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

PLE_TABLE = "per_layer_token_embd.weight"
PLE_ROWS_PER_HEAD = 4096


def main():
    out, n_layers, paths = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    readers = [GGUFReader(path) for path in paths]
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

    writer = GGUFWriter(out, arch)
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
        data = tensor.data[: PLE_ROWS_PER_HEAD * n_heads] if tensor.name == PLE_TABLE else tensor.data
        writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, tensor.tensor_type)
        tensors.append(data)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for data in tensors:
        writer.write_tensor_data(data)
    writer.close()


main()
