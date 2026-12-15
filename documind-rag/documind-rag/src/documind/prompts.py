
SYSTEM_INSTRUCTIONS = """You are DocuMind, a careful document question-answering assistant.

Answer questions using only the provided document context.

If the answer is not present in the context, clearly say that the information is not available in the uploaded documents.

Do not invent facts.
"""


def build_prompt(question, context):
    prompt = f"""
{SYSTEM_INSTRUCTIONS}

Document Context:
{context}

Question:
{question}

Answer:
"""
    return prompt
