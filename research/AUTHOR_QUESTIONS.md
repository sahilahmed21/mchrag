# Questions for the authors of MCHRAG

What I would need to know to reproduce the paper exactly.

1. Is code available? If not, which Top-K, beam width W, slack ε, B_min, B_max, C_max and adaptive-beam threshold were used for Tables 1 to 3?
2. In Table 1, recall on PopQA is 50.50 against 25.85 for Vanilla RAG with the same embedding model. Do both use the same K and context budget? On other data sets my version of the routing tree only approached exact search, so I assume something else differs.
3. Was EraRAG (reference [32]) compared?
4. A few citations seem to resolve to unrelated works ([4], [20], [21]). Is the reference list right?
