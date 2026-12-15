
from documind.prompts import build_prompt


def test_build_prompt():
    question = "What is Python?"
    context = "Python is a programming language."

    prompt = build_prompt(question, context)

    assert question in prompt
    assert context in prompt
    assert "DocuMind" in prompt
