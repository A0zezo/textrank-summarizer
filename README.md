# textrank-summarizer

Extractive summarisation with TextRank: build a graph of sentences weighted by word overlap, run PageRank's iteration on it, and return the highest-scoring sentences in their original order.

## Layout

```
textrank/rank.py       rank, summarize, similarity, split_sentences
tests/test_rank.py    6 tests
demo.py               the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
7 sentences, ranked by TextRank score:
  0.2085  The index is usually approximate, so recall has to be measured rather than assumed.
  0.1122  A retrieval system turns a query into an embedding and searches an index for close vectors.
  0.1079  Measuring recall at k tells you how often the true nearest neighbour is in the returned list.
  0.0214  HNSW builds a layered graph and walks it greedily from the top layer down.
  0.0214  The office coffee machine broke again on Tuesday.
  0.0214  Chunking decisions change what the embeddings can find in the first place.
  0.0214  A reranker then scores the shortlist with a slower but more accurate model.

summary, in the order the sentences appear:
  - A retrieval system turns a query into an embedding and searches an index for close vectors.
  - The index is usually approximate, so recall has to be measured rather than assumed.
  - Measuring recall at k tells you how often the true nearest neighbour is in the returned list.

picked sentences [1, 2, 5] of 7
the off-topic sentence scored 0.0214
```

`python -m pytest -q`:

```
......                                                                   [100%]
6 passed in 0.01s
```

## What the numbers say

- Seven sentences are ranked; the top score 0.2085 goes to the sentence about measuring recall, and the retrieval sentence follows at 0.1122.
- The off-topic sentence about the coffee machine scores 0.0214, the floor, tied with three others that share no content words with anything.
- The three-sentence summary is sentences 1, 2 and 5, returned in that order rather than by score, so it reads as prose.
- Similarity is bounded: identical sentences score 1.0, disjoint ones 0.0.

## Limits

- Sentence splitting is a regex on `.`, `!` and `?`, so abbreviations split sentences wrongly. The dedicated sentence splitter in my own `sentence-boundary-detector` is better and not used here.
- The graph is undirected and weighted by overlap of content words only. There is no stemming, no embeddings, and no position prior, so a sentence that repeats common words can win.
- Sentences with no overlap all tie at the floor, so the tie-break is arbitrary; the demo shows four of them at 0.0214.
- Purely extractive: it cannot write a sentence that is not in the source, and it does not compress one.
- O(n^2) similarity over sentences, which is fine for an article and wrong for a book.
