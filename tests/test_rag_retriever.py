# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from app.rag import LlamaCppEmbeddings, RAGRetriever


class FakeKnowledgeBase:
    def __init__(self):
        self.queries = []

    def search(self, query, n_results):
        self.queries.append(query)
        return [
            {
                "content": f"result for {query}",
                "metadata": {"source": "doc", "chunk": 1},
                "distance": 0.2,
            },
            {
                "content": "low relevance",
                "metadata": {"source": "other", "chunk": 1},
                "distance": 0.9,
            },
        ][:n_results]


def test_retriever_deduplicates_multi_query_results_and_applies_similarity_floor():
    kb = FakeKnowledgeBase()
    retriever = RAGRetriever(kb, n_results=3, min_relevance=0.75)

    results = retriever.retrieve(["cake", "birthday cake"])

    assert kb.queries == ["cake", "birthday cake"]
    assert len(results) == 1
    assert results[0]["distance"] == 0.2


def test_llama_embeddings_fail_instead_of_returning_fake_zero_vectors(monkeypatch):
    class Response:
        def raise_for_status(self):
            raise RuntimeError("embedding server unavailable")

    class Client:
        def __init__(self, timeout):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr("app.rag.httpx.Client", Client)

    with pytest.raises(RuntimeError, match="embedding server unavailable"):
        LlamaCppEmbeddings()(["test"])
