#!/usr/bin/env python3
"""List the kernels that keep registers or private arrays in memory, in a binary built ahead of time for one GPU.

Usage: spills.py <libggml-sycl.so | any file with the device images>

The numbers are bytes per hardware thread, from the .ze_info section of the device images. The compiler warnings about
spills are not a complete list. ESIMD kernels report one number for both, shown as spill.
"""
import re
import struct
import subprocess
import sys

ELF64_SHDR = "<IIQQQQIIQQ"


def ze_info_sections(blob):
    """Yield the .ze_info text of each device image, an ELF file inside the host binary."""
    for match in re.finditer(rb"\x7fELF\x02\x01", blob):
        base = match.start()
        if base == 0:
            continue
        shoff, = struct.unpack_from("<Q", blob, base + 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, base + 0x3A)
        headers = [struct.unpack_from(ELF64_SHDR, blob, base + shoff + i * shentsize) for i in range(shnum)]
        names = base + headers[shstrndx][4]
        for name, _, _, _, offset, size, *_ in headers:
            if blob.startswith(b".ze_info\0", names + name):
                yield blob[base + offset:base + offset + size].decode()


def field(kernel, key):
    match = re.search(rf"\b{key}: +(\d+)", kernel)
    return int(match.group(1)) if match else 0


def main():
    rows = {}
    n_kernels = 0
    for text in ze_info_sections(open(sys.argv[1], "rb").read()):
        for kernel in re.split(r"\n  - name: +", text.split("\nkernels_misc_info:")[0])[1:]:
            name = kernel.split("\n", 1)[0].strip("'")
            n_kernels += 1
            spill, private = field(kernel, "spill_size"), field(kernel, "private_size")
            scratch = re.search(r"type: +scratch\s+usage: +\w+\s+size: +(\d+)", kernel)
            if scratch and not spill and not private:
                spill = int(scratch.group(1))
            if spill or private:
                rows[name] = (spill, private, field(kernel, "simd_size"), field(kernel, "grf_count"))

    demangled = subprocess.run(["c++filt"], input="\n".join(rows), capture_output=True, text=True, check=True).stdout
    print("spill  private  simd  grf  kernel")
    for (spill, private, simd, grf), name in sorted(zip(rows.values(), demangled.splitlines()), reverse=True):
        name = re.sub(r"typeinfo name for |sycl::_V1::(detail::half_impl::|ext::oneapi::)?", "", name)
        print(f"{spill:5}  {private:7}  {simd:4}  {grf:3}  {name}")
    n_spill = sum(row[0] > 0 for row in rows.values())
    n_private = sum(row[1] > 0 for row in rows.values())
    print(f"{n_kernels} kernels, {n_spill} with spills, {n_private} with private memory")


main()
