from app.embeddings import FakeEmbedder


def test_fake_embedder_is_deterministic_and_normalized():
    embedder = FakeEmbedder(dimension=64)
    first = embedder.embed(["o gato dormiu"])[0]
    second = embedder.embed(["o gato dormiu"])[0]
    assert first == second
    assert len(first) == 64
    assert abs(sum(v * v for v in first) - 1.0) < 1e-9
