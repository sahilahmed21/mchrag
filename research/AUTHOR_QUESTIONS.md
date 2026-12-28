# Questions for the MCHRAG authors

A draft of the letter; not sent yet.

Subject: Settings and code for MCHRAG (ICMR 2026)

Hello,

I implemented MCHRAG from the paper (build, insertion, routing) for a small open-source arXiv reader, and compared it with exact
search on PopQA, QuALITY, HotpotQA and MuSiQue as released by DIGIMON: https://github.com/sahilahmed21/mchrag. A few questions:

1. Is code available, or could you share Top-K, beam width W, slack ε, B_min, B_max, C_max and the adaptive-beam threshold used for Tables 1 to 3?
2. What differs between MCHRAG and Vanilla RAG in Table 1 besides the index? With the same reader, embeddings and number of passages, my tree finds almost the same passages as exact search, so the answers are about as good and not better.
3. Outside PopQA, the baseline values in Table 1 equal those in Table 2 of EraRAG (your reference [32]), which used Llama-3.1-8B as the reader. Were the baselines run again with Qwen3-32B? Did you compare against EraRAG itself?
4. Does the candidate ratio in Figure 5a count the centroids compared during routing, or only the chunks?
5. Figure 5b shows the incremental cost. Do you have the rebuild times it is compared with, and the beam used for insertion?
6. A few citations seem to resolve to unrelated works ([4], [20], [21]). You may want to check the reference list.

Thank you for the paper.
