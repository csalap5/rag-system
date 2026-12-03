import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rag.generation import generate_answer
from rag.retrieval import SearchResult, retrieve_and_rerank


class FakeTokenizer:
    chat_template = "test template"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return list(range(sum(len(message["content"].split()) for message in messages)))


class FakeGenerator:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1000))
        self.messages = None

    def __call__(self, messages, **kwargs):
        self.messages = messages
        return [{"generated_text": messages + [{"role": "assistant", "content": "An answer [1]."}]}]


class PipelineTests(unittest.TestCase):
    def test_retrieval_reranks_candidates_and_caps_query_count(self):
        collection = Mock()
        collection.count.return_value = 2
        collection.query.return_value = {
            "documents": [["first", "second"]],
            "metadatas": [[
                {"source": "first.txt", "page": 0, "chunk": 0},
                {"source": "second.pdf", "page": 2, "chunk": 1},
            ]],
            "distances": [[0.1, 0.3]],
        }
        embedding = Mock()
        embedding.encode.return_value.tolist.return_value = [[0.1, 0.2]]
        reranker = Mock()
        reranker.predict.return_value = [0.2, 0.9]
        results = retrieve_and_rerank(collection, embedding, reranker, "question", 10, 1)
        self.assertEqual(results[0].source, "second.pdf")
        self.assertEqual(results[0].page, 2)
        self.assertEqual(collection.query.call_args.kwargs["n_results"], 2)

    def test_prompt_uses_fitting_sources_and_labels(self):
        generator = FakeGenerator()
        results = [
            SearchResult("brief evidence", "notes.pdf", 3, 0, 0.8, 1.0),
            SearchResult("long " * 100, "other.txt", None, 1, 0.7, 0.5),
        ]
        answer = generate_answer(generator, "What happened?", results, max_input_tokens=60, max_new_tokens=10)
        self.assertEqual(answer.text, "An answer [1].")
        self.assertEqual(answer.sources, results[:1])
        self.assertEqual(answer.omitted_count, 1)
        self.assertIn("[1] notes.pdf, page 3", generator.messages[1]["content"])

    def test_empty_results_do_not_call_generator(self):
        generator = Mock()
        answer = generate_answer(generator, "question", [])
        self.assertIn("don't know", answer.text)
        generator.assert_not_called()

    def test_generator_requires_chat_template(self):
        generator = FakeGenerator()
        generator.tokenizer.chat_template = None
        result = SearchResult("evidence", "notes.txt", None, 0, 0.8, 1.0)
        with self.assertRaisesRegex(ValueError, "chat template"):
            generate_answer(generator, "question", [result])


if __name__ == "__main__":
    unittest.main()