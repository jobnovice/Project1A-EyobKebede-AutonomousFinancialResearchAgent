import json

import pytest

from agent import core
from agent.parser import parse_disambiguation


def _ambiguous_state() -> core.ResearchState:
    return {
        "raw_query": "What's happening with the banks?",
        "query_type": "ambiguous",
        "companies": [],
        "clarifications": None,
        "resolved_query": None,
        "disambiguation_strategy": None,
        "clarifying_questions": [],
        "assumptions": [],
        "research_plan": [],
        "current_step_index": 0,
        "plan_revision_count": 0,
        "gathered_data": {},
        "tool_call_log": [],
        "chain_results": [],
        "memory_hits": 0,
        "total_api_calls": 0,
        "iteration_count": 0,
        "draft_report": None,
        "conflicts_detected": [],
        "conflicts_resolved": [],
        "verified_claims": [],
        "flagged_claims": [],
        "hallucination_count": 0,
        "final_report": None,
        "confidence_scores": {},
        "evaluation_metrics": {},
        "session_id": "test-challenge-6",
        "completed_at": None,
        "error_log": [],
    }


def test_bank_sector_query_is_classified_as_ambiguous():
    result = core.node_analyze_query(_ambiguous_state())

    assert result["query_type"] == "ambiguous"
    assert result["companies"] == []


def test_specific_banking_query_does_not_trigger_ambiguity():
    state = _ambiguous_state()
    state["raw_query"] = "How did JPMorgan's net interest margin change last quarter?"
    result = core.node_analyze_query(state)

    assert result["query_type"] == "analytical"
    assert result["companies"] == ["JPM"]


def test_parse_disambiguation_rejects_too_many_questions():
    response = json.dumps({
        "strategy": "clarify",
        "clarifying_questions": ["Region?", "Period?", "Which issue?"],
        "assumptions": [],
        "resolved_query": "Summarize the banking sector.",
    })

    with pytest.raises(ValueError, match="at most two"):
        parse_disambiguation(response)


def test_disambiguator_persists_assumptions_and_resolved_query(monkeypatch):
    response = json.dumps({
        "strategy": "assume",
        "clarifying_questions": [],
        "assumptions": [{
            "assumption": "Focus on the U.S. commercial banking sector.",
            "rationale": "The original query names no region or institution.",
        }],
        "resolved_query": (
            "Summarize recent U.S. commercial banking sector developments, "
            "risks, and key indicators."
        ),
    })
    monkeypatch.setattr(core, "_call_llm", lambda *_: response)

    result = core.node_disambiguate_query(_ambiguous_state())

    assert result["disambiguation_strategy"] == "assume"
    resolved_query = result["resolved_query"]
    assert resolved_query is not None
    assert resolved_query.startswith("Summarize recent U.S.")
    assert result["assumptions"][0]["assumption"] == (
        "Focus on the U.S. commercial banking sector."
    )
    assert result["clarifying_questions"] == []


def test_clarify_strategy_without_followup_is_reported_as_provisional(monkeypatch):
    response = json.dumps({
        "strategy": "clarify",
        "clarifying_questions": ["Which region and period do you mean?"],
        "assumptions": [],
        "resolved_query": "Provide a broad, non-geographic banking-sector overview.",
    })
    monkeypatch.setattr(core, "_call_llm", lambda *_: response)

    result = core.node_disambiguate_query(_ambiguous_state())
    report = core.node_generate_report({
        **result,
        "draft_report": "# Banking Sector Overview",
        "hallucination_count": 0,
        "confidence_scores": {},
        "chain_results": [],
    })["final_report"]

    assert report is not None
    assert "Which region and period do you mean?" in report
    assert "unanswered in this run" in report
    assert "Assumptions:" in report
    assert "broad sector-level overview" in report


def test_disambiguation_failure_is_visible_in_state(monkeypatch):
    def fail(*_):
        raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(core, "_call_llm", fail)

    result = core.node_disambiguate_query(_ambiguous_state())

    assert result["disambiguation_strategy"] == "fallback"
    assert result["error_log"] == ["Query disambiguation error: LLM unavailable"]
    assert result["clarifying_questions"]
    assert result["assumptions"]


def test_full_graph_uses_resolved_query_and_reports_scope(monkeypatch):
    disambiguation = {
        "strategy": "assume",
        "clarifying_questions": [],
        "assumptions": [{
            "assumption": "Analyze the U.S. commercial banking sector.",
            "rationale": "The query names no region or individual institution.",
        }],
        "resolved_query": "Summarize recent U.S. commercial banking sector trends.",
    }
    plan = {
        "plan_id": "challenge-6",
        "query_summary": "Summarize banking trends",
        "query_type": "ambiguous",
        "companies": [],
        "estimated_tool_calls": 1,
        "steps": [{
            "step_id": 1,
            "description": "Retrieve banking-sector context",
            "tool": "web_search",
            "params": {"query": disambiguation["resolved_query"], "num_results": 3},
            "depends_on": [],
            "fallback_if_fails": None,
            "optional": False,
        }],
    }
    planner_inputs = []

    def fake_llm(system, user, **_):
        if "Query Analyst" in system:
            return json.dumps(disambiguation)
        if "Planner for ARA-1" in system:
            planner_inputs.append(user)
            return json.dumps(plan)
        if "Executor for ARA-1" in system:
            return (
                "THOUGHT: Retrieve scoped sector context.\n"
                "ACTION:\n"
                + json.dumps({
                    "tool": "web_search",
                    "params": {"query": disambiguation["resolved_query"], "num_results": 3},
                })
                + "\nOBSERVATION: Mock results.\nDECIDE: step_complete"
            )
        if "Verifier for ARA-1" in system:
            return json.dumps({
                "hallucination_count": 0,
                "unsupported_claims": [],
                "verified_claims_count": 0,
                "confidence_score": 0.8,
            })
        raise AssertionError(f"Unexpected LLM prompt: {system[:80]}")

    class _Context:
        def __init__(self, session_id):
            self.session_id = session_id

        def update(self, _state):
            return {"pct_used": 0}

        def should_summarise(self):
            return False

        def has_headroom(self):
            return True

    class _EpisodicMemory:
        def get_summary(self, _query_type):
            return ""

        def log_session(self, _state):
            pass

    monkeypatch.setattr(core, "_call_llm", fake_llm)
    monkeypatch.setattr(core, "ContextManager", _Context)
    monkeypatch.setattr(core, "get_episodic_memory", lambda: _EpisodicMemory())

    result = core.run_agent(
        "What's happening with the banks?",
        mock_data={"web_search": {"results": [{"title": "Mock sector context"}]}},
    )

    assert result["resolved_query"] == disambiguation["resolved_query"]
    assert result["total_api_calls"] == 1
    assert "Resolved research query: " + disambiguation["resolved_query"] in planner_inputs[0]
    final_report = result["final_report"]
    assert final_report is not None
    assert "## Query Scope and Disambiguation" in final_report
    assert disambiguation["assumptions"][0]["assumption"] in final_report
