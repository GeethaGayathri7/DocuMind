
from documind.chunking import clean_text, split_text, create_chunks


def test_clean_text():
    text = "Hello    World"
    assert clean_text(text) == "Hello World"


def test_split_text():
    text = "one two three four five"
    chunks = split_text(text, chunk_size=3, overlap=1)

    assert chunks == ["one two three", "three four five"]


def test_create_chunks():
    text = "Hello    World"
    chunks = create_chunks(text, chunk_size=2, overlap=0)

    assert chunks == ["Hello World"]
