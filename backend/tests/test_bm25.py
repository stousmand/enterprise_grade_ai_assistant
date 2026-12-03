from assistant.retrieval.bm25 import BM25Encoder, tokenize, token_id


def test_tokenize_lowercases_drops_stopwords_and_plurals():
    assert tokenize("The Outages of the GATEWAYS") == ["outage", "gateway"]
    assert tokenize("policies and incidents") == ["policy", "incident"]
    assert tokenize("the bank's status") == ["bank", "status"]
    assert tokenize("TLS-certificate expiry 2025") == ["tls-certificate", "expiry", "2025"]


def test_token_ids_are_stable():
    assert token_id("leave") == token_id("leave") != token_id("leaves")


def encoder() -> BM25Encoder:
    return BM25Encoder().fit(
        [
            "Annual leave is 25 days. Leave requests need two weeks notice.",
            "Certificate rotation failed and the certificate expired.",
            "Database failover was not rehearsed.",
        ]
    )


def score(query: str, document: str, bm25: BM25Encoder) -> float:
    q, d = bm25.encode_query(query), bm25.encode_document(document)
    weights = dict(zip(d.indices, d.values, strict=True))
    return sum(v * weights.get(i, 0.0) for i, v in zip(q.indices, q.values, strict=True))


def test_relevant_document_scores_higher():
    bm25 = encoder()

    leave = score("annual leave", "Annual leave is 25 days.", bm25)
    other = score("annual leave", "Certificate rotation failed.", bm25)

    assert leave > other == 0


def test_query_weights_sum_to_one():
    vector = encoder().encode_query("certificate failover")

    assert abs(sum(vector.values) - 1) < 1e-9
    assert vector.indices == sorted(vector.indices)


def test_empty_inputs_give_empty_vectors():
    bm25 = encoder()

    assert bm25.encode_query("the and of").is_empty()
    assert bm25.encode_document("").is_empty()
    assert BM25Encoder().encode_document("unfitted").is_empty()


def test_repeated_terms_saturate():
    bm25 = encoder()

    once = bm25.encode_document("leave")
    many = bm25.encode_document("leave " * 50)

    assert many.values[0] < 2.2 * once.values[0]
