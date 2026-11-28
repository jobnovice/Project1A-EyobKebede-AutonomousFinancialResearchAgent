from tools.fact_checker import fact_checker


def test_contradicted_claim_is_not_verified(monkeypatch):
    monkeypatch.setattr(
        "tools.fact_checker._fetch_sources",
        lambda *_args, **_kwargs: ["Official source: revenue was $100B."],
    )
    monkeypatch.setattr(
        "tools.fact_checker._verify_with_llm",
        lambda *_args, **_kwargs: {
            "status": "CONTRADICTED",
            "confidence": 0.95,
            "supporting": [],
            "contradicting": ["The source says $100B."],
            "explanation": "The claim conflicts with the source.",
        },
    )

    result = fact_checker("Revenue was $200B.")

    assert result["verification_status"] == "CONTRADICTED"
    assert result["verified"] is False


def test_supported_claim_requires_threshold(monkeypatch):
    monkeypatch.setattr(
        "tools.fact_checker._fetch_sources",
        lambda *_args, **_kwargs: ["Official source: revenue was $100B."],
    )
    monkeypatch.setattr(
        "tools.fact_checker._verify_with_llm",
        lambda *_args, **_kwargs: {
            "status": "SUPPORTED",
            "confidence": 0.95,
            "supporting": ["The source says $100B."],
            "contradicting": [],
            "explanation": "The source supports the claim.",
        },
    )

    result = fact_checker("Revenue was $100B.")

    assert result["verification_status"] == "SUPPORTED"
    assert result["verified"] is True
