# Public-release verification, 30 December 2026

- All runtime source files and four NPZ checkpoints match the delivered RC16 bytes. Count: 10,339 learned scalars (separate heads); all checkpoint SHA-256 checks passed.
- Built a Python wheel 0.1.0rc16 from the public source without dependencies. CLI and compiled Python files passed.
- Functional recheck using the privately held actual EPIC-KITCHENS feature sample: temporal stream produced 459 queries, 2,462 model parameters, 4,687 actual feature frames; retained at most 98 frames. No new accuracy claim.
- Actual private Aria token archive replay: 80 queries, 44,110 spatial tokens and 632 audio channel tokens. Read-only replay, not new inference.
- No original sensor media, actual feature archives, point-cloud payloads, populated offline viewers, or internal research logs in the public release. Source and pretrained checkpoint files only; research-only scope and upstream source attribution.
