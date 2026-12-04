# Owner commissioning — preliminary checklist

**Do not execute a physical workload merely because the software builds.** This is an owner-controlled staging plan, not electrical certification, an installation script, or a guarantee of compatibility. Commissioning mission produces the executable kit.

## Before energizing K80s

- Check actual Xeon motherboard, slot/riser/switch documentation, supported firmware resources and PSU/cabling with competent hardware guidance. Three K80s have a combined rated board maximum of 900 W before host and other loads.
- K80 uses an auxiliary 8-pin CPU-style connector; use manufacturer-specified compatible cabling/adapters and power supply/riser ratings. Do not improvise wiring, use SATA-powered risers, or rely on software power caps for safety.
- Passive server heatsinks require verified forced airflow and mechanical support for each card. Do not energize without suitable cooling and power. Establish explicit abort conditions before testing.
- Legacy R470/CUDA stack needs an isolated, maintainable host profile. No public-facing listener or weakened security controls. Driver and OS selection remain owner decisions.

## Finite progression

| Stage | Required witness before proceeding |
|---|---|
| 0 Host | Stable CPU/RAM/storage/OS, actual inventory, reviewed power and airflow arrangement |
| 1 One card | Native-slot enumeration of both devices and read-only thermal/link/error observations |
| 2 Single GPU | Native build and bounded smoke/known dense model; stop on adverse result |
| 3 Both GPUs | Matched layer-split comparison on same board, actual peer capabilities |
| 4 x1 | Same known-good board, model and settings; measure actual negotiated link and transfers |
| 5 Two cards | Four devices, individual budgets, conventional model and finite runs |
| 6 Three cards | Six devices, shared-uplink observations, explicit plan; progress from controls to MoE |
| 7 Qwen4 | Text-only, CPU PLE placement, conservative context; increase precision/context only if qualified |

At each stage stop and retain evidence if power/airflow is suspect, temperature/clock behavior is abnormal, a device disappears, Xid/AER errors occur, or numerical/model gates fail. Do not hot-plug cards/risers or change firmware settings automatically. Do not run simultaneous full load during enumeration. Power down and follow hardware documentation before changing topology.

## Read-only discovery (owner-operated after approval)

Candidate tools: lscpu, free, lspci -t / lspci -vv, nvidia-smi, nvidia-smi topo -m, nvcc --version. Actual commands/options depend on the installed OS/driver. Capture missing/unsupported queries as such; redact public outputs. No privileged operation required by default. CUDA device UUID/PCI identity must be used locally to map cards across restarts; publish sanitized aliases only.

## First inference

Use the exact Runtime-provided binary and verified flags, then the Commissioning-generated explicit local model/placement plan. Never copy a modern example with unsupported Flash Attention, CUDA graphs or device flags blindly. Start with small dense reference, then conventional MoE, then Qwen4. No downloads or workloads run by this document. Wait for actual runtime and commissioning handoffs; see ROADMAP.md.
