# Bibliography and scientific model registry

Identifiers in this registry belong to the `llama.cpp` RTX 4070 (`sm_89`) optimization documentation under `docs/bibliography/`.
They use a one-file-per-entry layout (`docs/bibliography/README.md` + `BIB-<NNN>.md`), with the top-level summary index kept at `docs/BIBLIOGRAPHY.md` so all project knowledge stays inside `docs/`.

Provenance claims are strictly separated in every entry:
- `STANDARD_REFERENCE`: canonical published paper, textbook, or vendor architecture/programming manual cited from standard technical literature. Unless explicitly stated otherwise, the original PDF or specification page was not opened in this workspace, so no unverified page numbers, DOIs, or equation numbers are claimed.
- `VERIFIED_SOURCE_CODE`: mathematical formula, quantization block layout, kernel structure, or threshold read directly from `/projects/llama.cpp` source files.
- `MEASURED_LOCAL`: quantitative throughput, kernel duration, register/spill count, occupancy, VRAM usage, or perplexity measured on this machine's RTX 4070 (`AD104`, `sm_89`, CUDA `13.4.92`, Driver `620.73.04`) and recorded under `profiling/`.
- `DERIVED`: analytical identity, bit-level equivalence, or roofline calculation derived directly from verified hardware specifications or source code definitions.
- `ASSUMED`: heuristic threshold or modeling assumption whose validity holds empirically on the tested models (`Qwen3.8-27B` and `Qwen4-35B-A3B`) rather than by general proof.
- `WEB_VERIFIED`: the cited arXiv abstract page, DOI record, vendor documentation page or repository was opened in this workspace and its title and identifiers match the citation. Numbers quoted from such a source are the authors' claims for their hardware, not local measurements. Items that could not be opened are marked `UNVERIFIED` inline.
- `CANDIDATE`: a technique not implemented in this fork. Any gain stated for the RTX 4070 is an estimate until a `MEASURED_LOCAL` ABBA result replaces it. Before proposing one, check `docs/DEFECTS.md` for a recorded negative result on the same idea.

Conventions for adding or updating an entry:
1. Create one file `docs/bibliography/BIB-<NNN>.md` starting on line 1 with `## BIB-<NNN> - <Title>`.
2. Keep prose in English, use pure ASCII text (no emdashes, unicode arrows, or unicode math symbols outside KaTeX), and do not hard-wrap prose mid-sentence.
3. Use KaTeX (`$...$` / `$$...$$`) with ASCII LaTeX commands for equations, paired with a symbol table (`| Symbol | Meaning | Unit |`), `**Validity:**`, `**Adaptations:**`, `**Implementation:**`, and `**Checks:**`.
4. Cross-reference related `BIB-<NNN>` and `DEF-<NNN>` entries explicitly, and update the summary table in `docs/BIBLIOGRAPHY.md` in numeric ID order.
5. When a new entry cites an older `BIB` or `DEF` entry, add the new entry to the older one's closing `**Cited by candidate entries:**` line, so links work in both directions.
6. Techniques ranked in `docs/BIBLIOGRAPHY.md` carry stable `CAND-<NN>` ids. Never renumber them; add new ones at the end.
