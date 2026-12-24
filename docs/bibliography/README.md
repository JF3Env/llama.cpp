# Bibliography and scientific model registry

This folder holds one file per entry, `BIB-<NNN>.md`. The index is [docs/BIBLIOGRAPHY.md](../BIBLIOGRAPHY.md). The entries belong to two efforts in this repository: the CUDA backend on an RTX 4070 (`AD104`, `sm_89`) and the SYCL backend on an Intel Arc Pro B70 (`BMG-G31`, Xe2).

Where to look:
- What an entry is about and what kind of evidence it has: the index.
- Whether an idea works on the B70, was refuted, or is open: [STATUS.md](STATUS.md). No other file keeps that state.
- The same for the RTX 4070: [docs/DEFECTS.md](../DEFECTS.md).
- How to build, measure and check quality: [docs/PLAYBOOK.md](../PLAYBOOK.md).

## Provenance tags

Every claim in an entry carries one of these tags:
- `STANDARD_REFERENCE`: a published paper, textbook or vendor manual that is cited from standard literature. Unless the entry says otherwise, the original was not opened in this workspace, so no page numbers, DOIs or equation numbers are claimed.
- `VERIFIED_SOURCE_CODE`: a formula, block layout, kernel structure or threshold read in the source files of this repository. Name the file and, where it helps, the commit.
- `MEASURED_LOCAL`: a number measured on this machine. Always name the card, the date and the result file or command, for example `MEASURED_LOCAL` (Arc B70, 2026-12-24, `20261224-005840-ablation-iq4`). Older entries often leave this out. In entries of the CUDA effort the tag means the RTX 4070 (CUDA `13.4.92`, driver `620.73.04`, raw data under `profiling/`).
- `DERIVED`: calculated from hardware data, source code or measured values. A projected speed is `DERIVED`, never `MEASURED_LOCAL`.
- `ASSUMED`: a guess or threshold that fits the tested models (`Qwen3.8-27B` and `Qwen4-35B-A3B`) and is not proven in general.
- `WEB_VERIFIED`: the cited page was opened in this workspace, and its title and identifier match the citation. Numbers from such a source are the claims of its authors for their hardware. Sources that could not be opened are marked `UNVERIFIED`.
- `CANDIDATE`: a proposal. Its gains are estimates until a measurement replaces them.

Two rules for wording:
- Output of the compiler (registers, spills, instruction counts) is not a measurement of speed.
- "KL = 0", "bit-exact" and "lossless" need a comparison with a reference: the command, the reference file, the build and the result. Without it, write that the change is lossless by design in exact arithmetic and was not measured.

## Rules for entries

1. One file `BIB-<NNN>.md`, starting on line 1 with `## BIB-<NNN> - <Title>`. The title names the topic. It holds no speeds and no exclamation marks.
2. English prose in plain ASCII, without em dashes, arrows or mathematical symbols outside KaTeX. No line breaks inside a sentence.
3. Equations in KaTeX (`$...$` or `$$...$$`) with a table of symbols (`| Symbol | Meaning | Unit |`), followed by `**Validity:**`, `**Adaptations:**`, `**Implementation:**` and `**Checks:**`.
4. Name related `BIB-<NNN>` and `DEF-<NNN>` entries. When a new entry cites an older one, add it to the line `**Cited by candidate entries:**` of the older one, so that links work in both directions.
5. Ids of entries (`BIB`), defects (`DEF`) and candidates (`CAND`) are never reused, renumbered or deleted. New candidates go to the end of their list in the index file.
6. When a later result contradicts an entry, keep the text and add a line below the title: `**Correction (YYYY-MM-DD):** <what is wrong, what is right, and the source>`.
7. Before you propose a technique, look for it in STATUS.md and DEFECTS.md. A proposal names the test that would refute it.

## Rows of the index

`| ID | Topic | Scope | Evidence | Note |`

- Topic: at most 110 characters, what the entry is about, without results.
- Scope: `cuda`, `sycl`, `spec`, `model`, `quant`, `kv` or `method`. A `+` marks extra sections on chip or power physics, `off` marks an entry outside the scope of the project.
- Evidence: the short form of the tags above (`ref`, `code`, `measured`, `derived`, `assumed`, `web`).
- Note: only when the entry was checked again, a few words.
