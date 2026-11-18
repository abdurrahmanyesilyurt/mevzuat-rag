Retrieval on 60 answerable questions, embedding model `intfloat/multilingual-e5-large`.

Metrics are over the top-k retrieved chunks mapped to their articles.

| Retrieval | hit@1 | hit@3 | hit@6 | recall@6 | recall@10 | MRR | p50 ms |
|---|---|---|---|---|---|---|---|
| keyword (ts_rank) | 0.20 | 0.38 | 0.47 | 0.42 | 0.53 | 0.31 | 9 |
| keyword (BM25) | 0.53 | 0.67 | 0.77 | 0.72 | 0.78 | 0.61 | 63 |
| vector (e5) | 0.75 | 0.90 | 0.92 | 0.88 | 0.93 | 0.82 | 72 |
| hybrid: vector + ts_rank | 0.52 | 0.68 | 0.78 | 0.76 | 0.87 | 0.63 | 80 |
| hybrid: vector + BM25 | 0.63 | 0.82 | 0.93 | 0.90 | 0.93 | 0.74 | 154 |
| hybrid: vector + BM25 + references | 0.63 | 0.82 | 0.93 | 0.90 | 0.93 | 0.74 | 161 |

hit@6 by question type:

| Retrieval | single | multi | explicit-ref |
|---|---|---|---|
| keyword (ts_rank) | 0.46 (n=46) | 0.50 (n=10) | 0.50 (n=4) |
| keyword (BM25) | 0.74 (n=46) | 0.80 (n=10) | 1.00 (n=4) |
| vector (e5) | 0.91 (n=46) | 0.90 (n=10) | 1.00 (n=4) |
| hybrid: vector + ts_rank | 0.83 (n=46) | 0.60 (n=10) | 0.75 (n=4) |
| hybrid: vector + BM25 | 0.91 (n=46) | 1.00 (n=10) | 1.00 (n=4) |
| hybrid: vector + BM25 + references | 0.91 (n=46) | 1.00 (n=10) | 1.00 (n=4) |
