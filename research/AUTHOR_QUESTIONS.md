# Draft: questions for the MCHRAG authors

Not sent. Send it yourself if you wish.

Subject: Settings and code for MCHRAG (ICMR 2026)

Hello,

I reimplemented parts of MCHRAG while building a small open-source arXiv reader, and have a few questions.

1. Is code available, or could you share the values of Top-K, beam width W, slack ε, B_min, B_max, C_max and the adaptive-beam threshold used for Tables 1 to 3?
2. In Table 1, recall on PopQA is 50.50 against 25.85 for Vanilla RAG with the same embedding model. Do both use the same K and context budget? On other data sets my version of the routing tree only approached exact search, so I assume something else differs.
3. Did you compare against EraRAG (your reference [32])?
4. A few citations seem to resolve to unrelated works ([4], [20], [21]). You may want to check the reference list.

Thank you for the paper.
