"""Rank the sentences of a paragraph and take the top three as a summary."""
from textrank import rank, summarize

text = (
    "A retrieval system turns a query into an embedding and searches an index for close vectors. "
    "The index is usually approximate, so recall has to be measured rather than assumed. "
    "HNSW builds a layered graph and walks it greedily from the top layer down. "
    "The office coffee machine broke again on Tuesday. "
    "Measuring recall at k tells you how often the true nearest neighbour is in the returned list. "
    "Chunking decisions change what the embeddings can find in the first place. "
    "A reranker then scores the shortlist with a slower but more accurate model."
)

ranked = rank(text)
print(f"{len(ranked)} sentences, ranked by TextRank score:")
for sentence, score in sorted(ranked, key=lambda item: item[1], reverse=True):
    print(f"  {score:.4f}  {sentence}")

summary = summarize(text, sentences=3)
print()
print("summary, in the order the sentences appear:")
for sentence in summary:
    print(f"  - {sentence}")

original = [sentence for sentence, _ in ranked]
picked = [original.index(sentence) + 1 for sentence in summary]
print()
print(f"picked sentences {picked} of {len(original)}")
print(f"the off-topic sentence scored {dict(ranked)['The office coffee machine broke again on Tuesday.']:.4f}")
