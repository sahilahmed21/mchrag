# Questions for the authors of MCHRAG

What I would need to know to reproduce the paper exactly.

1. Is code available? If not, which Top-K, beam width W, slack ε, B_min, B_max, C_max and adaptive-beam threshold were used for Tables 1 to 3?
2. What differs between MCHRAG and Vanilla RAG in Table 1 besides the index? With the same reader, embeddings and number of passages, my tree finds almost the same passages as exact search, so the answers are about as good and not better.
3. Outside PopQA, the baseline values in Table 1 equal those in Table 2 of EraRAG (reference [32]), which used Llama-3.1-8B as the reader. Were the baselines run again with Qwen3-32B? Was EraRAG itself compared?
4. Does the candidate ratio in Figure 5a count the centroids compared during routing, or only the chunks?
5. Figure 5b shows the incremental cost. What are the rebuild times it is compared with, and which beam was used for insertion?
6. A few citations seem to resolve to unrelated works ([4], [20], [21]). Is the reference list right?
