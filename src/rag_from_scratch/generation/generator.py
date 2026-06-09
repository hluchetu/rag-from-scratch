from rag_from_scratch.generation.prompts import PROMPT_TEMPLATE


class Generator:
    def __init__(self, llm_fn: callable):
        self.llm_fn = llm_fn

    def generate(self, question: str, chunks: list[dict]) -> str:
        context = "\n\n".join([chunk["content"] for chunk in chunks])
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        answer = self.llm_fn(prompt)
        return answer
