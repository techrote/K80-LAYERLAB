# Mission issue index — registered 4 December 2026

The four open issues are the entry points for independent Sol XHigh runs. Their normative mission texts and common contracts were introduced at [9636b534](https://github.com/techrote/K80-LAYERLAB/commit/9636b53483acd621d028229bed95be676de1ebdf). All mission branches start from the subsequent common issue-registration baseline; see each issue for its exact starting commit. Do not initialize another repository.

| Issue | Mission | Branch | Exclusive source/evidence paths |
|---|---|---|---|
| [#1](https://github.com/techrote/K80-LAYERLAB/issues/1) | [KEPLER-INFERENCE-RUNTIME-001](missions/KEPLER-INFERENCE-RUNTIME-001.md) | research/kepler-inference-runtime-001 | runtime/, compatibility/, evidence/runtime/ |
| [#2](https://github.com/techrote/K80-LAYERLAB/issues/2) | [PCIE-X1-LAYER-FABRIC-001](missions/PCIE-X1-LAYER-FABRIC-001.md) | research/pcie-x1-layer-fabric-001 | fabric/, benchmarks/pcie/, evidence/fabric/ |
| [#3](https://github.com/techrote/K80-LAYERLAB/issues/3) | [SPARSE-MOE-DEVRIG-ADMISSION-001](missions/SPARSE-MOE-DEVRIG-ADMISSION-001.md) | integration/sparse-moe-devrig-admission-001 | commissioning/, models/, tools/, evidence/commissioning/ |
| [#4](https://github.com/techrote/K80-LAYERLAB/issues/4) | [QWEN4-HETEROGENEOUS-RESIDENCY-001](missions/QWEN4-HETEROGENEOUS-RESIDENCY-001.md) | research/qwen4-heterogeneous-residency-001 | architectures/qwen4/, benchmarks/qwen4/, evidence/qwen4/ |

All four may begin software preparation concurrently. #1 owns common runtime compatibility; #2 owns placement and transfer tooling; #3 owns model registry, commissioning and benchmark orchestration; #4 owns Qwen4-specific reference/architecture work and coordinates common backend patches with #1. See ROADMAP.md for handoff dependencies. Post claims and source-bound results on the corresponding issue. Root, contracts and shared CI remain integration-owned.

All four remain unassigned and open until workers claim them. No physical operation, paid compute, unattended model downloads, automatic merges, or promotion authorized.
