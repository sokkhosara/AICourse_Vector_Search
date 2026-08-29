INSTRUCTIONS = '''
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
'''

PROMPT_TEMPLATE = '''
QUESTION: {question}

CONTEXT:
{context}
'''.strip()


class RAGBase_Gemini:
    def __init__(
        self,
        index,
        client,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        course='llm',
        model='gemini-3.6-flash'
    ):
        self.index = index
        self.client = client
        self.instructions = instructions
        self.course = course
        self.prompt_template = prompt_template
        self.model = model

    def search(self, query, num_results=5):
        import os
        boost_dict = {'question': 3.0, 'section': 0.5}
        filter_dict = {'course': self.course}
        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def build_context(self, search_results):
        lines = []
        for doc in search_results:
            lines.append(doc.get('section', ''))
            lines.append('Q: ' + doc.get('question', ''))
            lines.append('A: ' + doc.get('answer', ''))
            lines.append('')
        return '\n'.join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(question=query, context=context)

    def llm(self, prompt, return_full_response=False):
        import os
        from google import genai
        from google.genai import types
        GOOGLE_API_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "system_instruction": self.instructions,
                "temperature": 0.2
            }
        )
        if return_full_response:
            return response
        return response.text

    def rag(self, query, return_full_response=False):
        import os
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        return self.llm(prompt, return_full_response=return_full_response)


class RAGVector_Gemini(RAGBase_Gemini):
    def __init__(self, embedder, **kwargs):
        super().__init__(**kwargs)
        self.embedder = embedder

    def search(self, query, num_results=4):
        query_vector = self.embedder.encode(query)
        filter_dict = {'course': self.course}
        return self.index.search(
            query_vector,
            num_results=num_results,
            filter_dict=filter_dict
        )