# Issue #3 source-bound commissioning qualification — 2026-12-04

**Draft/HOLD.** Tested implementation commit `4e6504c78d3f2b78c5a21a64de5a17fb2b0acfb1`, tree `4398fd56d6540283b026284b120f46150dd38abb`, exact source blobs and commands in source-manifest.json. Source-file and baseline-contract identities matched the local tested bytes; GitHub DNS was unavailable for a sandbox checkout. The authenticated repository connection published the source. No hardware, model downloads, installation, launch of inference, or paid compute occurred.

## Executed qualification
- Host CPU unittest: 29/29 passed, no skips, 3.202 s, exit 0.
- Six synthetic topology/placement scenarios: 1, 2, 4, 6 devices; native-width and x1/shared uplinks; 18 baseline-schema validations; six injected per-device oversubscriptions refused; all inference NOT RUN.
- Bootstrap semantic example checks passed; three baseline examples also independently schema-validated, including synthetic PLE fit arithmetic.
- Explicit owner inventory approval absent: exit 2 before subprocess invocation.
- Registry, bounded matrix and pointer planner executed. The matrix enumerates potential cases, not executed benchmarks.
- Official Qwen2.5-1.5B-Instruct Q4_K_M publisher LFS pointer pinned in models/control-pointer.json; 1,117,320,736 bytes, 2 GiB additional disk reserve, 3,264,804,384 bytes estimated storage threshold. No artifact downloaded or local model hash verified; source URL/revision and LFS digest are recorded.

## Gate disposition
PASS: isolated software tests, synthetic schema/replay and refusal tests, source binding.
HOLD/BLOCKED: observed topology, qualified runtime build/flags, exact Fabric placement receipt, actual model bytes and full provenance, Qwen4 graph/PLE, hybrid cache/other graph-specialized launches, allocation verification, real CPU/GPU matched quality and throughput, transfer telemetry.
NOT RUN: physical inventory, GPU inference and stress; owner activation.
Software defaults: Linux Python 3.11+, standard library-first, optional jsonschema validator, conservative allowlist, 512–2048 context, one-shot bounded launch, provisional lane-local digest-bound sidecar. Shared contracts unchanged. No assertion that all GGUF types are supported or that successful process exit proves model/placement correctness.

## Reproduction
From checkout of the source commit:
```sh
K80_CONTRACTS_DIR=contracts python -m unittest discover -s commissioning -p 'test_*.py' -v
python commissioning/replay.py --schemas contracts
python contracts/check_examples.py
```
Use the existing commissioning/README.md owner procedure. Do not skip electrical, cooling, observed topology and runtime gates. Do not execute a GPU launch on this receipt alone.
