# Qwen4 sequence-order sparse selection — source-only oracle

Scope: tiny host correctness control, no model files or hardware accessed.

Pinned llama.cpp source:
- [memory hybrid index](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/llama-memory-hybrid-idx.cpp#L813-L828)
- [mask and tail](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/llama-memory-hybrid-idx.cpp#L944-L998)
- [scores and selection](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp#L879-L955)

For Qwen4's order-based pooling, physical cache row order is not sequence order and position alone is insufficient to identify a query in the presence of repeated positions. Using the query's rank in the sorted (position, cell) sequence, the complete visible pool count is floor((rank+1)/block), and the unfinished tail count is (rank+1) mod block. At most budget/block *visible* pools compete; the unfinished tail is retained independently. Thus a 2048-token block budget with block size 4 can retain up to 2051 cells. No masked future/cross-sequence pools may appear in selection even if a padded top-k returns them.

The standalone oracle accepts finite post-rectification scores for visible blocks only, then emits physical rows and a dense mask. It deliberately does not validate pooling weights, RoPE, cache persistence/repool optimization, exact backend tie order, numerical precision, or throughput. This is a correctness specification for eventual sparse-mask implementations, not a production kernel. The edit test checks regrouping by rebuilding from the edited sequence rather than implementing persistent cache invalidation.

Reproduce from architectures/qwen4:
`python -m unittest -v test_qsa_order_oracle`

2027-01-01 CloudPC: five test methods passed, including noncontiguous physical rows and positions, repeated-position distinct cells, a zero-valued visible score, causal exclusion even with high scores, sequence isolation, tail retention independent of selected pool, regrouping after deletion, and six malformed-input negative cases. No installed weights touched, no Xeon workload, no K80 qualification or speed claims.

