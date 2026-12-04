# K80-LAYERLAB — execution contract v1

This is the common authority for all four Sol XHigh missions. Read README, ROADMAP, STATUS, SOURCES, contracts/README and your issue/mission before work. Owner directions take precedence. Report conflicts instead of silently rewriting these contracts.

## Authority and concurrency

- Work only in the named isolated branch and exclusive paths. Post a brief issue claim including exact starting commit, owned paths, expected handoffs and any existing work discovered. Inspect issue comments and branch heads first.
- Runtime owns runtime/ and compatibility/. Fabric owns fabric/ and benchmarks/pcie/. Commissioning owns commissioning/, models/ and tools/. Qwen4 owns architectures/qwen4/ and benchmarks/qwen4/.
- Each lane may put source-bound receipts beneath evidence/<lane>/ (runtime, fabric, commissioning, qwen4) only. Other evidence is read-only.
- Root files, contracts/, missions/, shared CI, issue map and common baseline are integration-owned. Propose changes in issue comments with schema diff, compatibility rationale, fixtures and affected consumers. Do not edit them independently. No overlapping shared-work PRs.
- Branch/PR dependencies are pinned commit or artifact identities, not latest mutable branch names. A donor's independent PASS applies only to its recorded scope and bytes. Keep donor trees intact; resolve incompatible changes through explicit coordination.
- All lanes may begin concurrently with synthetic fixtures and read-only source inspection. Runtime compatibility and Fabric contracts gate actual integrated device execution, not preparatory software. Qwen4 must use a pinned Qwen4-capable runtime or a separately reviewed architecture port; coordinate all shared compatibility patches with Runtime.
- Do not modify k80nsai, llama.cpp upstream or other repositories. k80nsai's approximate binary arithmetic is separate; consume its proven compatibility work read-only. Never overwrite local unpublished work or reset another worker's branch.

## Execution and delivery

Implement, execute available tests, retain failures, correct, retest, then deliver. Plans, source inspection and authored tests alone are not implementation or execution evidence. Start with the smallest real end-to-end control; do not wait for every ambitious model to qualify. Keep ordinary reference inference separate from approximation experiments.

Each handoff states exact source/commit/tree, dependency and model pins, commands, tool versions, exit codes, test count, artifact digests, evidence scope and remaining blockers. Use PASS / FAIL / BLOCKED / INCONCLUSIVE / NOT RUN / N/A per gate. An unavailable tool or GPU is BLOCKED/NOT RUN, never PASS. Synthetic topology, CPU tests, CUDA build, native SASS inspection, non-Kepler GPU execution, physical GK210 operator execution and full model generation are separate scopes.

Never auto-merge, mark Ready, close another issue, force-push, change repo settings, or promote hardware/production status without explicit owner approval. Open Draft/HOLD PRs, or deliver local patch + manifest if writes are unavailable. No new paid/expensive hosted workloads; no credentials, model weights, personal prompts, private identifiers, raw unredacted device logs or secrets in Git. Public evidence must use sanitized stable aliases, relative paths, hashes and intentional public test data.

## Physical boundaries

No live device access, PCIe tests, driver/OS installation, firmware/BIOS modification, power-limit or clock changes, ACS/IOMMU bypass, machine security weakening, hardware stress, or model download without separate owner permission. Prepare offline tooling and owner-operated bounded procedures. Read-only inventory and actual physical operation are different stages; running even inventory on owner machines needs authorization. Never bypass cooling, power or cable verification. Stop on electrical/thermal symptoms, device loss, Xid/AER errors or other owner-defined aborts. No commands that automatically advance from inventory to load. No internet-facing service; use local-only defaults. Review licenses and pin executable dependencies, do not execute unreviewed model remote code automatically.

## Common invariants

All byte fields are integer bytes; distinguish decimal GB from binary GiB. Physical topology is measured, not inferred from card marketing or CUDA ordinal. No aggregate-VRAM fit claim without per-device allocation proof. Every plan binds to exact model files, context, cache dtype, runtime build and topology. The default resident-layer path has no repeated weight streaming; explicitly label CPU-resident PLE/expert computation and host staging. Actual copy accounting, fallback and model fidelity must be measured. Qwen4 has multiple residual streams; measure actual graph transfers, not a single hidden-vector assumption. Native Kepler support requires real native sm_37 code and execution, not PTX-only output or newer-GPU success.

See [evidence policy](evidence/README.md) and [contracts](contracts/README.md). Independent review and owner physical admission are mandatory before promotion.
