"""Offline unit tests: no Qdrant, model weights, or API calls."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import agentic
import baseline
from evaluate import judge_answer, report, retrieval_metrics, sample_questions, summarize
from prepare import chunk_text
from search import format_context, rank_lists, select_context


def hit(i, doc, text="Example evidence for query."):
    return {
        "chunk_id": str(i),
        "document_id": doc,
        "source_url": f"https://example.org/{doc}",
        "text": text,
    }


class FakeSearch:
    args = SimpleNamespace(top_k=10, context_chars=24000)

    def __init__(self):
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        return [hit(1, "a"), hit(2, "b")] if len(self.queries) == 1 else [hit(3, "c"), hit(1, "a")]


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def complete(self, *args, **kwargs):
        self.calls.append({"cost_usd": 0.001, "prompt_tokens": 100, "completion_tokens": 20})
        return next(self.outputs)


class Tests(unittest.TestCase):
    def test_baseline(self):
        result = baseline.run("question", FakeSearch(), FakeLLM(["answer [S1]"]))
        self.assertEqual(result["retrieval_steps"], 1)
        self.assertEqual(result["usage"]["llm_calls"], 1)
        self.assertEqual(result["retrieved_document_ids"], ["a", "b"])

    def test_agentic(self):
        s = FakeSearch()
        result = agentic.run(
            "question",
            s,
            FakeLLM(
                [{"sufficient": False, "next_query": "second"}, {"sufficient": True}, "answer"]
            ),
        )
        self.assertEqual(s.queries, ["question", "second"])
        self.assertEqual(set(result["retrieved_document_ids"]), {"a", "b", "c"})
        self.assertEqual(result["usage"]["llm_calls"], 3)

    def test_agent_preserves_original_query(self):
        question = "first fact and second fact"
        s = FakeSearch()
        result = agentic.run(question, s, FakeLLM([{"sufficient": True}, "answer"]))
        self.assertEqual(s.queries, [question])
        self.assertEqual(result["retrieved_document_ids"], ["a", "b"])
        self.assertEqual(result["usage"]["llm_calls"], 2)

    def test_agent_bound(self):
        s = FakeSearch()
        result = agentic.run(
            "question",
            s,
            FakeLLM(
                [
                    {"sufficient": False, "next_query": "second"},
                    {"sufficient": False, "next_query": "third"},
                    "answer",
                ]
            ),
        )
        self.assertEqual(result["retrieval_steps"], 3)
        self.assertEqual(result["usage"]["llm_calls"], 3)

    def test_no_repeat(self):
        s = FakeSearch()
        result = agentic.run(
            "question", s, FakeLLM([{"sufficient": False, "next_query": "QUESTION"}, "answer"])
        )
        self.assertEqual(result["retrieval_steps"], 1)

    def test_context(self):
        ids, context = select_context([hit(1, "a"), hit(2, "a"), hit(3, "b"), hit(4, "c")], 2, 1000)
        self.assertEqual(ids, ["a", "b"])
        self.assertEqual([r["chunk_id"] for r in context], ["1", "3", "2"])
        self.assertLessEqual(len(format_context(context)), 1000)
        self.assertEqual(
            rank_lists([[hit(2, "b"), hit(1, "a")], [hit(1, "a")]])[0]["chunk_id"], "1"
        )

    def test_retrieval(self):
        metrics = retrieval_metrics(["a", "b"], ["x", "a", "a"])
        self.assertEqual(metrics["recall_at_10"], 0.5)
        self.assertEqual(metrics["mrr_at_10"], 0.5)
        self.assertEqual(metrics["all_sources_hit_at_10"], 0)

    def test_judge_and_report(self):
        r = baseline.run("q", FakeSearch(), FakeLLM(["answer"]))
        judge_answer(
            {"question": "q", "answers": ["answer"], "ground_truth_docs": []},
            r,
            FakeLLM([{"correctness": 5, "completeness": 4, "groundedness": 3}]),
        )
        self.assertEqual(r["judge_scores"]["answer_quality"], 4)
        r.update(
            status="ok",
            pipeline="baseline",
            type="factual",
            retrieval_metrics=retrieval_metrics(["a"], ["a"]),
        )
        with tempfile.TemporaryDirectory() as d:
            report([r], Path(d), False)
            self.assertTrue((Path(d) / "report.md").exists())
        self.assertEqual(summarize([r])["judged"], 1)

    def test_stratified(self):
        rows = [{"id": f"{t}{i}", "type": t} for t in "abc" for i in range(40)]
        sample = sample_questions(rows, 12)
        self.assertEqual([sum(r["type"] == t for r in sample) for t in "abc"], [4, 4, 4])

    def test_offsets(self):
        def tokenizer(text, **kwargs):
            import re

            spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            return {"offset_mapping": spans, "input_ids": list(range(len(spans) + 2))}

        text = "один два три четыре пять шесть"
        chunks = list(chunk_text(text, tokenizer, 3, 1))
        self.assertEqual([c[2] for c in chunks], ["один два три", "три четыре пять", "пять шесть"])
        self.assertTrue(all(text[a:b] == t for a, b, t in chunks))


if __name__ == "__main__":
    unittest.main()
