import random

from agent import core
from agent.circuit_breaker import CircuitBreaker
from agent.error_handler import FailureInjector
from agent.parser import ReActStep, ResearchPlan, VerificationResult
from memory.context_manager import ContextManager
from memory.episodic import _compute_tool_performance


class _ContextManager(ContextManager):
    def __init__(self, session_id="test"):
        self.session_id = session_id

    def update(self, state: dict) -> dict[str, int]:
        del state
        return {"pct_used": 0}

    def should_summarise(self):
        return False

    def has_headroom(self):
        return True


def _state() -> core.ResearchState:
    return {
        "raw_query": "Find recent MSFT news",
        "query_type": "factual",
        "companies": ["MSFT"],
        "clarifications": None,
        "research_plan": [{
            "step_id": 1,
            "description": "Search recent news",
            "tool": "web_search",
            "params": {"query": "MSFT news", "num_results": 5},
            "fallback_if_fails": "news_sentiment",
        }],
        "current_step_index": 0,
        "plan_revision_count": 0,
        "gathered_data": {},
        "tool_call_log": [],
        "chain_results": [],
        "memory_hits": 0,
        "total_api_calls": 0,
        "iteration_count": 0,
        "draft_report": None,
        "error_log": [],
        "conflicts_detected": [],
        "conflicts_resolved": [],
        "verified_claims": [],
        "flagged_claims": [],
        "hallucination_count": 0,
        "final_report": None,
        "confidence_scores": {},
        "evaluation_metrics": {},
        "session_id": "test",
        "completed_at": None,
    }


def _run_step(monkeypatch, *, mock_data=None, decision="step_complete"):
    react = ReActStep(
        thought="Search news",
        tool_name="web_search",
        tool_params={"query": "MSFT news", "num_results": 5},
        observation="",
        decision=decision,
        raw="test",
    )
    monkeypatch.setattr(core, "build_executor_prompt", lambda *_: "")
    monkeypatch.setattr(core, "_call_llm", lambda *_: "test")
    monkeypatch.setattr(core, "parse_react_step", lambda _: react)
    return core.node_execute_step(
        _state(),
        mock_data=mock_data,
        context_manager=_ContextManager(),
    )


def test_core_retries_then_falls_back_and_tracks_source(monkeypatch):
    primary_calls = []
    fallback_calls = []

    def failing_search(**params):
        primary_calls.append(params)
        raise RuntimeError("Simulated network connection error")

    def news_fallback(**params):
        fallback_calls.append(params)
        return {"articles": [{"title": "MSFT news"}]}

    monkeypatch.setattr(core, "TOOL_DISPATCH", {
        "web_search": failing_search,
        "news_sentiment": news_fallback,
    })
    monkeypatch.setattr(core, "_CIRCUIT_BREAKER", CircuitBreaker(failure_threshold=1))
    monkeypatch.setattr(core, "MAX_RETRIES_PER_TOOL", 2)
    monkeypatch.setattr("agent.error_handler.time.sleep", lambda _: None)

    result = _run_step(monkeypatch, decision="fallback_needed")

    assert len(primary_calls) == 3
    assert len(fallback_calls) == 1
    assert result["total_api_calls"] == 4
    assert "news_sentiment_step1" in result["gathered_data"]
    assert "web_search_step1" not in result["gathered_data"]
    assert [entry["status"] for entry in result["tool_call_log"]] == [
        "failed", "failed", "failed", "success"
    ]
    assert all(entry["tool"] == "web_search" for entry in result["tool_call_log"][:3])
    assert result["tool_call_log"][-1]["tool"] == "news_sentiment"
    assert result["chain_results"][0].used_fallback

    report = core.node_generate_report({
        **result,
        "draft_report": "Research summary",
        "hallucination_count": 0,
        "confidence_scores": {"overall": 0.8},
    })
    assert report["final_report"] is not None
    assert "Data Availability Notes" in report["final_report"]
    assert "web_search" in report["final_report"]
    assert report["confidence_scores"]["overall"] == 0.8
    assert report["confidence_scores"]["data_availability"] == 1.0

    recovered = _run_step(monkeypatch, decision="step_complete")
    assert len(primary_calls) == 3
    assert len(fallback_calls) == 2
    assert recovered["total_api_calls"] == 1
    assert recovered["tool_call_log"][0]["status"] == "skipped_circuit_open"


def test_core_preserves_explicit_mock_mode(monkeypatch):
    monkeypatch.setattr(
        core,
        "execute_with_fallbacks",
        lambda **_: (_ for _ in ()).throw(AssertionError("real path was called")),
    )

    result = _run_step(monkeypatch, mock_data={
        "web_search": {"results": [{"title": "Mock news"}]},
    })

    assert result["total_api_calls"] == 1
    assert result["gathered_data"]["web_search_step1"]["mock"] is True
    assert result["chain_results"] == []


def test_core_retry_attempts_respect_global_tool_budget(monkeypatch):
    def failing_search(**_):
        raise RuntimeError("Simulated network connection error")

    monkeypatch.setattr(core, "TOOL_DISPATCH", {"web_search": failing_search})
    monkeypatch.setattr(core, "_CIRCUIT_BREAKER", CircuitBreaker(failure_threshold=1))
    monkeypatch.setattr(core, "MAX_RETRIES_PER_TOOL", 4)
    monkeypatch.setattr(core, "MAX_TOOL_CALLS", 2)
    monkeypatch.setattr("agent.error_handler.time.sleep", lambda _: None)

    result = _run_step(monkeypatch)

    assert result["total_api_calls"] == 2
    assert [entry["status"] for entry in result["tool_call_log"]] == [
        "failed", "failed", "skipped_call_budget"
    ]
    performance = _compute_tool_performance(result["tool_call_log"])
    assert performance["web_search"]["calls"] == 2
    assert result["chain_results"][0].degraded
    report = core.node_generate_report({
        **result,
        "draft_report": "Research summary",
        "hallucination_count": 0,
        "confidence_scores": {"overall": 0.8},
    })
    assert report["final_report"] is not None
    assert "[DATA UNAVAILABLE]" in report["final_report"]
    assert report["confidence_scores"]["overall"] == 0.0
    assert report["confidence_scores"]["data_availability"] == 0.0


def test_full_agent_recovers_under_seeded_tool_failures(monkeypatch):
    plan = ResearchPlan(
        plan_id="failure-injection",
        query_summary="Find recent MSFT news",
        query_type="factual",
        companies=["MSFT"],
        estimated_tool_calls=1,
        steps=[{
            "step_id": 1,
            "description": "Search recent news",
            "tool": "web_search",
            "params": {"query": "MSFT news", "num_results": 5},
            "depends_on": [],
            "fallback_if_fails": "news_sentiment",
            "optional": False,
        }],
        raw="test",
    )
    react_step = ReActStep(
        thought="Search recent news",
        tool_name="web_search",
        tool_params={"query": "MSFT news", "num_results": 5},
        observation="",
        decision="step_complete",
        raw="test",
    )
    verification = VerificationResult(
        hallucination_count=0,
        unsupported_claims=[],
        verified_claims_count=1,
        confidence_score=0.9,
        raw="test",
    )

    class _EpisodicMemory:
        def get_summary(self, _query_type):
            return ""

        def log_session(self, _state):
            pass

    primary_injector = FailureInjector(failure_rate=0.5, failure_type="network")
    fallback_injector = FailureInjector(failure_rate=0.5, failure_type="network")

    def web_search(**_params):
        return {"results": [{"title": "MSFT news"}]}

    def news_fallback(**_params):
        return {"articles": [{"title": "MSFT news"}]}

    monkeypatch.setattr(core, "build_planner_prompt", lambda *_: "")
    monkeypatch.setattr(core, "build_executor_prompt", lambda *_: "")
    monkeypatch.setattr(core, "build_verifier_prompt", lambda: "")
    monkeypatch.setattr(core, "_call_llm", lambda *_args, **_kwargs: "test")
    monkeypatch.setattr(core, "parse_plan", lambda _response: plan)
    monkeypatch.setattr(core, "parse_react_step", lambda _response: react_step)
    monkeypatch.setattr(core, "parse_verification", lambda _response: verification)
    monkeypatch.setattr(
        core,
        "synthesise",
        lambda _state: {"draft_report": "MSFT research summary", "conflicts_resolved": []},
    )
    monkeypatch.setattr(core, "ContextManager", _ContextManager)
    monkeypatch.setattr(core, "get_episodic_memory", lambda: _EpisodicMemory())
    monkeypatch.setattr(core, "MAX_RETRIES_PER_TOOL", 2)
    monkeypatch.setattr("agent.error_handler.time.sleep", lambda _delay: None)
    monkeypatch.setattr(core, "TOOL_DISPATCH", {
        "vector_db_search": lambda **_params: {"results": [], "results_count": 0},
        "web_search": primary_injector.wrap(web_search),
        "news_sentiment": fallback_injector.wrap(news_fallback),
    })

    trial_count = 300
    recovered_count = 0
    fallback_count = 0
    degraded_count = 0
    total_failures = 0
    total_attempts = 0
    random_state = random.getstate()
    try:
        random.seed(20261116)
        for _ in range(trial_count):
            primary_injector.reset()
            fallback_injector.reset()
            monkeypatch.setattr(
                core,
                "_CIRCUIT_BREAKER",
                CircuitBreaker(failure_threshold=3, reset_timeout_s=300),
            )

            state = core.run_agent("Find recent MSFT news")
            chain_result = state["chain_results"][0]
            recovered_count += int(chain_result.success)
            fallback_count += int(chain_result.used_fallback)
            degraded_count += int(chain_result.degraded)
            assert state["final_report"]
            assert state["total_api_calls"] <= core.MAX_TOOL_CALLS
            if chain_result.degraded:
                assert "[DATA UNAVAILABLE]" in state["final_report"]
            elif chain_result.used_fallback:
                assert "Data Availability Notes" in state["final_report"]

            for attempt in chain_result.attempts:
                total_attempts += len(attempt.attempt_log)
                total_failures += sum(
                    entry["status"] == "failed" for entry in attempt.attempt_log
                )
    finally:
        random.setstate(random_state)

    recovery_rate = recovered_count / trial_count
    injection_rate = total_failures / total_attempts
    assert recovery_rate >= 0.95, f"Recovery rate was {recovery_rate:.1%}"
    assert 0.40 <= injection_rate <= 0.60, f"Injected failure rate was {injection_rate:.1%}"
    assert fallback_count > 0
    assert degraded_count + recovered_count == trial_count
    print(
        f"Full-agent failure injection: recovered={recovered_count}/{trial_count} "
        f"({recovery_rate:.1%}), fallback={fallback_count}, degraded={degraded_count}, "
        f"injected failures={injection_rate:.1%} over {total_attempts} physical attempts"
    )
