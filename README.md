# mevzuat-rag

[![ci](https://github.com/abdurrahmanyesilyurt/mevzuat-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/abdurrahmanyesilyurt/mevzuat-rag/actions/workflows/ci.yml)

**Citation-first question answering over Turkish legislation.** Ask *"Şantiyede bir işçimiz yaralandı,
SGK'ya ne zamana kadar bildirmeliyim?"* and get a short answer in which every statement points at the exact
paragraph it comes from (`6331 sayılı Kanun md. 14/2`), or an explicit *"bulamadım"* when the texts do not
say it. Retrieval quality is measured, not assumed: the numbers below come from the repo's own eval harness.

| | |
|---|---|
| **Corpus** | 5 texts from mevzuat.gov.tr: 6331 İş Sağlığı ve Güvenliği Kanunu, 4857 İş Kanunu, 6698 KVKK, 2872 Çevre Kanunu, İSG Risk Değerlendirmesi Yönetmeliği (473 chunks) |
| **Chunking** | Law-aware: BÖLÜM → MADDE (with its title) → fıkra → bent. A chunk never crosses an article, so every hit can be cited as "md. 10/1-2" |
| **Index** | PostgreSQL 18 + pgvector (HNSW, one partial index per embedding model), Turkish full-text search (snowball stemmer, GIN), BM25 computed in SQL |
| **Retrieval** | Local multilingual embeddings (`intfloat/multilingual-e5-large`, ONNX on CPU), BM25, explicit article references ("6698 sayılı Kanunun 11. maddesi"), reciprocal rank fusion |
| **Answers** | Claude via the official SDK; chunks are sent as `search_result` blocks with one text block per fıkra, so citations resolve to fıkra ranges; abstains when the context does not answer; server-side refusal fallback |
| **Evaluation** | 72-question golden set (46 single-article, 10 multi-article, 4 explicit-reference, 12 out-of-scope), retrieval metrics per configuration, answer metrics for grounding, citation accuracy and abstention |
| **Engineering** | FastAPI + CLI, incremental ingest by content hash, Docker Compose, 35 pytest tests (unit + Testcontainers against real pgvector), GitHub Actions |

![Terminal output of a search for "Yıllık izin kaç gün?" listing articles 56, 53 and 57 of the Labour Code with their scores](docs/images/search.png)

*Real output of `mevzuat-rag search` on the five indexed laws (first three hits). Every hit carries the paragraph it can be
cited as, and its rank in the vector and keyword searches. Article 53, second here, is the one that sets the number of days.*

## How it works

```mermaid
flowchart LR
    subgraph ingest["mevzuat-rag ingest"]
        raw["data/raw/*.txt<br/>mevzuat.gov.tr"] --> chunk["law-aware chunker<br/>MADDE · fıkra · bent"]
        chunk --> diff{"content hash<br/>changed?"}
        diff -->|yes| emb["e5-large<br/>passage: …"]
    end

    subgraph pg["PostgreSQL 18"]
        chunks[("chunks<br/>tsvector (turkish) · GIN")]
        vectors[("embeddings<br/>pgvector · HNSW per model")]
        stats[("lexeme_stats<br/>document frequencies")]
    end

    diff -->|yes| chunks
    emb --> vectors
    chunks --> stats

    q([question]) --> v["vector search<br/>query: …"]
    q --> k["BM25 in SQL"]
    q --> r["reference parser<br/>“6698 s. md. 11”"]
    v --> rrf["reciprocal rank fusion"]
    k --> rrf
    r --> rrf
    vectors -.-> v
    chunks -.-> k
    stats -.-> k
    rrf --> claude["Claude<br/>search_result blocks<br/>citations on"]
    claude --> a(["answer + [n] citations<br/>6331 s. Kanun md. 14/2"])
```

## Retrieval results

`mevzuat-rag eval-retrieval`, 60 answerable questions. Metrics are over the top-k retrieved **chunks** mapped
to their articles: hit@6 means an expected article is among the six chunks the answer model sees.

| Retrieval | hit@1 | hit@3 | hit@6 | recall@6 | recall@10 | MRR | p50 ms |
|---|---|---|---|---|---|---|---|
| keyword (ts_rank) | 0.20 | 0.38 | 0.47 | 0.42 | 0.53 | 0.31 | 9 |
| keyword (BM25) | 0.53 | 0.67 | 0.77 | 0.72 | 0.78 | 0.61 | 63 |
| vector (e5) | 0.75 | 0.90 | 0.92 | 0.88 | 0.93 | 0.82 | 72 |
| hybrid: vector + ts_rank | 0.52 | 0.68 | 0.78 | 0.76 | 0.87 | 0.63 | 80 |
| hybrid: vector + BM25 | 0.63 | 0.82 | 0.93 | 0.90 | 0.93 | 0.74 | 154 |
| **hybrid: vector + BM25 + references** (default) | 0.63 | 0.82 | 0.93 | 0.90 | 0.93 | 0.74 | 161 |

hit@6 by question type:

| Retrieval | single (46) | multi-article (10) | explicit reference (4) |
|---|---|---|---|
| keyword (ts_rank) | 0.46 | 0.50 | 0.50 |
| keyword (BM25) | 0.74 | 0.80 | 1.00 |
| vector (e5) | 0.91 | 0.90 | 1.00 |
| hybrid: vector + ts_rank | 0.83 | 0.60 | 0.75 |
| hybrid: vector + BM25 (+ references) | 0.91 | **1.00** | 1.00 |

What the numbers say:

1. **PostgreSQL's `ts_rank` is not a search ranking.** It has no IDF, so a question full of common words
   ("işveren", "işçi", "kanun") ranks generic chunks first. Computing Okapi BM25 in SQL, from tsvector positions
   and a `lexeme_stats` table filled by `ts_stat`, lifted keyword hit@6 from 0.47 to 0.77 and MRR from 0.31 to 0.61.
2. **A weak leg makes hybrid search worse.** Fusing vectors with `ts_rank` (0.78) scored *below* vectors alone
   (0.92). Fusion only pays off once both legs are good.
3. **Hybrid wins on coverage, vectors win on rank 1.** With BM25, hybrid finds every article of every
   multi-article question in the top six (1.00 vs 0.90) and has the best recall@6, but its hit@1 is lower than
   pure vector search (0.63 vs 0.75). The answer model reads all six chunks, so coverage is what matters for
   answers; the default is therefore hybrid. Down-weighting the keyword leg to 0.3 raised MRR by about 0.03 on
   both halves of the set, which is one or two questions, so the default stays unweighted.
4. **Explicit references** ("6698 sayılı Kanunun 11. maddesi") are fetched directly. All four such questions
   were already found by the other legs, so this does not move the table, but the lookup no longer depends on
   how an embedding model treats the number 11.

## Answer quality

`mevzuat-rag eval-answers` sends each of the 72 questions through retrieval and Claude and checks:
**grounded rate** (answers with at least one citation), **correct article cited**, **citation precision**
(share of cited articles that are expected ones), **false abstentions** on answerable questions, and
**abstention on out-of-scope questions** (kıdem tazminatı tavanı, kira artışı, trafik cezası…, which the
corpus does not cover). It also records tokens, latency and an estimated cost.

> This run needs an Anthropic API key and has not been run for this README yet. The results will be added
> here from `eval/results/answers.json`.

## Quick start

```bash
docker compose up -d db                      # PostgreSQL 18 + pgvector on localhost:55432
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

mevzuat-rag ingest            # first run downloads e5-large (~2.2 GB) and embeds 473 chunks (~4 min on CPU)
mevzuat-rag search "Yıllık izin kaç gün?"
mevzuat-rag eval-retrieval    # free, local

export ANTHROPIC_API_KEY=...  # only needed for answers
mevzuat-rag ask "İş kazasını SGK'ya en geç ne zaman bildirmeliyim?"
mevzuat-rag serve             # http://127.0.0.1:8000/docs
```

Running ingest again only touches what changed: unchanged documents are skipped by hash, and only chunks with
a new hash are re-embedded.

```bash
curl -s "localhost:8000/search?q=acil%20durum%20plan%C4%B1n%C4%B1%20kim%20haz%C4%B1rlar&k=3"
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Risk değerlendirmesi ekibinde kimler bulunur?"}'
```

`/ask` returns the answer text with `[n]` markers, the citations (`label`, `cited_text`, fıkra range, source
URL), the retrieved sources with their ranks in each leg, token usage and latency. `GET /articles/6331/10`
returns one full article with its numbered fıkras; the companion agent project uses it to verify every quote
it cites.

## Design decisions

- **Structure over size.** Generic splitters cut every N characters and produce chunks that start in one
  article and end in the next. Here a chunk is one or more consecutive fıkras of a single article (≤1,400
  characters, so it fits e5's 512-token window). A fıkra that is too long is split on bent boundaries, and each
  later part repeats the fıkra's lead-in sentence ("Aşağıdaki faaliyetlerde…") so a list item keeps its context.
  Every chunk is embedded with a header such as
  `6331 sayılı İş Sağlığı ve Güvenliği Kanunu › İKİNCİ BÖLÜM – … › Madde 10 – Risk değerlendirmesi…`.
- **Citations at fıkra level.** Claude cites whole text blocks of a `search_result`, so each fıkra is its own
  block and a citation maps back to `start_block_index…end_block_index` → "md. 10/1-2". An answer with no
  citation is reported as ungrounded rather than shown as fact.
- **One database.** Vectors, full-text index, BM25 statistics and metadata live in PostgreSQL, and ingest is
  transactional per document. The `embeddings.embedding` column has no fixed dimension; each model gets its
  own partial HNSW index (`(embedding::vector(1024)) … WHERE model = '…'`), so a second embedding model can be
  added and compared without a migration.
- **Local embeddings.** e5-large runs on CPU through ONNX: no per-call cost, no rate limit, and the corpus
  never leaves the machine. The E5 `query:` / `passage:` prefixes are applied, which the model was trained with.
- **Rank fusion, not score mixing.** Cosine similarity and BM25 live on unrelated scales; reciprocal rank
  fusion only uses ranks, so nothing has to be calibrated.
- **Retrieved text is data.** The system prompt tells the model that instructions inside search results are not
  to be followed, and the answer call has no tools, so injected text cannot trigger actions.
- **Current API surface.** No sampling parameters (the current API version rejects them), effort via
  `output_config`, `refusal` checked before reading content, and `fallbacks: "default"` so a safety decline is
  retried on a fallback model inside the same call.

## Project layout

```
src/mevzuat_rag/
  chunker.py      law-aware parsing and chunking
  store.py        PostgreSQL: schema, incremental upserts, pgvector search, BM25 in SQL
  embeddings.py   fastembed (e5-large) and a deterministic hashing embedder for tests
  references.py   "6698 sayılı Kanunun 11. maddesi" → (6698, 11)
  search.py       vector / keyword / reference legs and reciprocal rank fusion
  answer.py       Claude call with search_result blocks, citation parsing
  evaluation.py   retrieval and answer evals
  api.py, cli.py  FastAPI app and command line
eval/golden.jsonl  72 questions with expected articles and a verbatim evidence snippet each
eval/results/      committed eval outputs
```

## Limitations

- The golden set is small (60 answerable questions) and was drafted with LLM help; every expected article was
  checked against a verbatim evidence snippet from that article. Differences of a few hundredths are one or two
  questions.
- The texts are a snapshot retrieved on 2026-11-18. Amendment footnotes are dropped from the index, and later
  amendments are not reflected until the files are refreshed and re-ingested.
- Legislation text is reproduced from mevzuat.gov.tr; official texts may be freely reproduced under Article 31 of
  the Turkish Copyright Law (FSEK). This is a retrieval demo, not legal advice.

## Türkçe özet

Türk mevzuatı (6331 İSG, 4857 İş, 6698 KVKK, 2872 Çevre Kanunu ve İSG Risk Değerlendirmesi Yönetmeliği) üzerinde
çalışan, her cümlesini dayandığı fıkraya bağlayan bir soru-cevap sistemi. Metinler madde ve fıkra yapısına göre
bölünür, PostgreSQL'de pgvector ve Türkçe tam metin aramasıyla (SQL'de BM25) indekslenir, sonuçlar rank
fusion ile birleştirilir ve Claude'a kaynak gösterimi açık `search_result` blokları olarak verilir. 72 soruluk
test setiyle ölçülür: hibrit arama, cevap modelinin gördüğü ilk 6 parçada beklenen maddeyi soruların %93'ünde,
çok maddeli soruların tamamında buluyor.

## License

MIT for the code. Legislation texts in `data/raw` are official texts from mevzuat.gov.tr.
