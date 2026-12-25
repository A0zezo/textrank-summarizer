import pytest

from textrank import rank, similarity, split_sentences, summarize

TEXT = (
    "Vector databases store embeddings and answer nearest neighbour queries. "
    "An index such as HNSW makes nearest neighbour queries fast. "
    "Embeddings come from a model that maps text to vectors. "
    "The weather in Alexandria was warm today. "
    "Nearest neighbour search over embeddings is the core operation of a vector database."
)


def test_split_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("   ") == []
    with pytest.raises(TypeError):
        split_sentences(None)


def test_similarity_bounds():
    assert similarity("vector search over embeddings", "vector search over embeddings") == 1.0
    assert similarity("vector search", "weather in the city") == 0.0
    assert 0 < similarity("vector search over embeddings", "embeddings power vector search") <= 1


def test_ranking_favours_the_topic_sentence():
    ranked = rank(TEXT)
    scores = dict(ranked)
    off_topic = "The weather in Alexandria was warm today."
    best = max(scores, key=scores.get)
    assert best != off_topic
    assert scores[off_topic] < scores[best]


def test_summarize_returns_original_order():
    summary = summarize(TEXT, sentences=2)
    assert len(summary) == 2
    positions = [split_sentences(TEXT).index(sentence) for sentence in summary]
    assert positions == sorted(positions)


def test_summarize_more_sentences_than_exist():
    assert summarize("Only one sentence here.", sentences=3) == ["Only one sentence here."]


def test_validation():
    with pytest.raises(ValueError):
        rank("")
    with pytest.raises(ValueError):
        rank(TEXT, damping=1.0)
    with pytest.raises(ValueError):
        rank(TEXT, iterations=0)
    with pytest.raises(ValueError):
        summarize(TEXT, sentences=0)
