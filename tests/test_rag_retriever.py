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


class SpeakerScopedKnowledgeBase:
    def search(self, _query, n_results):
        return [
            {
                "content": "General robot facts.",
                "metadata": {"source": "general", "chunk": 1},
                "distance": 0.1,
            },
            {
                "content": "Colin's surname is Smith.",
                "metadata": {
                    "source": "colin",
                    "chunk": 1,
                    "person_id": "Colin",
                },
                "distance": 0.1,
            },
            {
                "content": "Dana's surname is Jones.",
                "metadata": {
                    "source": "dana",
                    "chunk": 1,
                    "person_id": "Dana",
                },
                "distance": 0.1,
            },
            {
                "content": "An unassigned private note.",
                "metadata": {
                    "source": "unassigned-private",
                    "chunk": 1,
                    "is_personal": True,
                },
                "distance": 0.1,
            },
        ][:n_results]


def test_retriever_deduplicates_multi_query_results_and_applies_similarity_floor():
    kb = FakeKnowledgeBase()
    retriever = RAGRetriever(kb, n_results=3, min_relevance=0.75)

    results = retriever.retrieve(["cake", "birthday cake"])

    assert kb.queries == ["cake", "birthday cake"]
    assert len(results) == 1
    assert results[0]["distance"] == 0.2


@pytest.mark.parametrize(
    ("person_id", "allow_personal_memory", "expected"),
    [
        ("unknown", False, ["general"]),
        ("Colin", True, ["general", "colin"]),
        ("Dana", True, ["general", "dana"]),
    ],
)
def test_retriever_filters_personal_memories_by_verified_speaker(
    person_id, allow_personal_memory, expected
):
    retriever = RAGRetriever(
        SpeakerScopedKnowledgeBase(), n_results=4, min_relevance=0.75
    )

    documents = retriever.retrieve(
        ["What is my name?"],
        person_id=person_id if allow_personal_memory else None,
        allow_personal_memory=allow_personal_memory,
    )

    assert [document["metadata"]["source"] for document in documents] == expected


def test_added_memory_chunks_receive_recorded_timestamp_without_losing_identity(
    monkeypatch,
):
    from app.rag import KnowledgeBase

    class Collection:
        def upsert(self, **values):
            self.values = values

    knowledge = KnowledgeBase.__new__(KnowledgeBase)
    knowledge.chunk_size = 200
    knowledge.chunk_overlap = 20
    knowledge._collection = Collection()
    monkeypatch.setattr("app.rag.time.time", lambda: 1_800_000_000)

    assert knowledge.add_document(
        "Colin's appointment is 2027-01-02.",
        metadata={"person_id": "Colin", "is_personal": True},
        doc_id="colin-plan",
    ) == 1

    metadata = knowledge._collection.values["metadatas"][0]
    assert metadata["timestamp"] == 1_800_000_000
    assert metadata["person_id"] == "Colin"
    assert metadata["is_personal"] is True
    assert knowledge._collection.values["documents"] == [
        "Colin's appointment is 2027-01-02."
    ]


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
