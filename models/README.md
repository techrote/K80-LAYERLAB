# Candidate registry and local manifest v1

`registry.json` lists candidate families, not verified models. It intentionally does not assert current GGUF release names, fit or license. No downloads. Authenticate exact upstream revisions and converter, review license and provenance, then create a private manifest containing:

- `id`, `status` (`VERIFIED_ARTIFACTS` only after independent provenance review), immutable `revision` (40/64 lowercase hex), `source`, `license`, `quantization`, `architecture` (GGUF general.architecture), `graph_requirements`, `decoder_layers`.
- `license_sha256`, `tokenizer_sha256`, `template_sha256`.
- ordered `artifacts`: `{name, role, bytes, sha256}`. Roles decoder, ple, tokenizer, template, license. Names are safe basenames and unique. Every decoder shard in canonical split order, separately pinned PLE if required, plus exact local tokenizer/template/license bytes. Source authentication, actual artifact retrieval and dependency/license review are manual gates; hashes are not signatures. `verify` checks local file bytes, GGUF tensor shape/storage, architecture and split order, and returns canonical manifest hash. No real manifest is admitted at this checkpoint.

Quantized file size, active parameter count and aggregate VRAM are not fit proofs. Unsupported tensor types and graph-specific cache/PLE requirements block exact accounting. Fabric owns layer optimization; Commissioning only checks the resulting budget and identities. Never commit model weights, owner paths or private prompts.
