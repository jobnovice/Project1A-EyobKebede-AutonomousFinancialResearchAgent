# ARA-1: Autonomous Financial Research Agent
## Project1A-EyobKebede-AutonomousFinancialResearchAgent

> 15-Day Agentic AI Project | **Day 9 of 15 complete** | Version 0.9

---

## What This Project Is

ARA-1 is a purpose-built agentic AI system that replicates the core workflow of a junior financial analyst: finding data from multiple sources, reconciling conflicts, and producing structured research reports. A junior analyst takes 2-5 days to produce a comprehensive report. ARA-1 targets sub-5-minute delivery.

**ARA-1 is not a chatbot.** It does not answer single-turn prompts, make investment recommendations, or fabricate data when sources are unavailable. It degrades gracefully and says so in the output.

---

## Current Status

**Legend:** ✅ built and validated | 🟡 built, not yet wired or fully tested | ⏳ not started | 👤 built outside the assistant sessions, not re-reviewed

### Where we are right now

Day 9 reliability deliverables and the Challenge 6 result are complete and locally validated. Reliability and Challenge 6 graph tests use failure injection or mocked LLM/tool responses; live API behavior has not been validated. Generalized query analysis and remaining edge cases are Day 10 work.

### Progress by day

| Day | Scope | Status |
|-----|-------|--------|
| 1 | Architecture spec, error log, system diagram | ✅ |
| 2 | 12 tool schemas, repo scaffold | ✅ |
| 3 | Environment setup, LLM integration, ChromaDB init | ✅ |
| 4 | Core agent loop (`prompts.py`, `parser.py`, `core.py`) | ✅ Challenge 1 validated with mock data |
| 5 | Real API tools: SEC EDGAR, financial data, web search, news sentiment, company profile | ✅ Challenges 1-2 pass in **mock mode only**; live-API runs not done |
| 6 | Memory: vector store, context manager, episodic memory | ✅ 39 tests in `tests/test_memory.py` |
| 7 | Remaining tools: earnings, peer comparison, calculator, fact checker, report generator | ✅ tools are present in `TOOL_DISPATCH`; Challenges 3-4 results not recorded |
| 8 | Synthesis: conflict resolver, narrative, engine | ✅ engine wired into `node_synthesize` |
| 9 | Error handling | ✅ implementation and local validation complete; live API behavior not validated |
| 10 | General query analysis and edge cases, Challenge 7 | 🟡 Challenge 6 disambiguation path is implemented; generalized analysis and remaining Day 10 tasks are open |
| 11+ | Evaluation dashboard, remaining challenges, stress testing, documentation (Day 14), final submission | ⏳ `evaluation/metrics.py` was built ahead of schedule |

### Day 9 breakdown

| Deliverable | Status |
|-------------|--------|
| `agent/error_handler.py`: retry with exponential backoff, `[DATA UNAVAILABLE]` degradation, failure injector | ✅ |
| `agent/fallback_chains.py`: chain executor, parameter translation, usable-data check, disclosure notes | ✅ shared by `ToolRegistry` and `core.py` |
| `agent/circuit_breaker.py`: per-tool closed/open/half-open states, 5-minute recovery delay, and single probe | ✅ implemented and unit-tested |
| `tools/tool_registry.py`: schema validation and shared retry/fallback/breaker delegation | ✅ duplicate fallback and breaker logic removed |
| Wire error handling + fallbacks + breaker into `core.py` | ✅ retries and fallback attempts count toward the tool-call budget; outputs keep actual source attribution; report includes availability notes |
| `results/challenge_6.md` (disambiguation logic + reference banking analysis) | ✅ local graph routing and reference analysis complete; live agent output pending |
| Failure injection through the full graph | ✅ 300 seeded runs with mocked LLM/synthesis and injected tool failures: 296/300 chains recovered (98.7%) at a 51.1% injected failure rate over 613 physical attempts; 36 used fallback and 4 degraded. Under the test model, two independent 50%-failure chains predict about 98.4% recovery |

### Validation evidence

| Suite | Result |
|-------|--------|
| `tests/test_memory.py` | 39 tests pass, including rejection of unverified memory writes |
| `tests/test_challenges_1_2.py` | Challenges 1-2 pass in mock mode |
| `tests/test_day4_challenge1.py` | Day 4 validation passes |
| Circuit breaker + fallback chains | 13 focused tests pass (`tests/test_circuit_breaker.py` and `tests/test_fallback_chains.py`), including the 300-second cooldown, independent 60-second probe deadline, error classification, and empty/single-attempt probe recovery |
| Core reliability integration | 4 focused tests pass in `tests/test_core_reliability.py`; includes the 300-run full-graph failure-injection experiment |
| Challenge 6 disambiguation | 7 focused tests pass in `tests/test_disambiguation.py`; includes graph routing, mocked LLM responses, resolved-query propagation, and report disclosures |
| Fact checker | 2 focused tests pass in `tests/test_fact_checker.py`; contradicted claims cannot become verified |
| Tool registry | 4 isolated registry tests pass; the 3 direct tool-implementation tests were not run because they may call external services |
| Synthesis, evaluation metrics, error handling, fallback chains | Validated by inline runs during development (conflict resolver, narrative, engine, 26 metrics, 8 error-handler checks, 14 fallback-chain checks). Synthesis/evaluation checks are not yet saved as test files. |

The test files use different runners. Use the project virtual environment after installing `requirements.txt`; for example:

```bash
.venv/bin/python -m unittest tests.test_circuit_breaker tests.test_fallback_chains
.venv/bin/python -m pytest -q tests/test_core_reliability.py tests/test_disambiguation.py tests/test_memory.py
```

### Known open items

1. **No automatic memory write:** the graph has no step that stores verified findings in long-term memory at session end. `vector_db_store` is only used if the plan calls it, so cross-session cache hits depend on that. Challenge 7 (memory-driven research) needs this.
2. **`node_evaluate` and `node_generate_report` are still basic.** `evaluation/metrics.py` (26 metrics) and `tools/report_gen.py` are not yet connected to them.
3. **Live-API runs:** Challenges 1-2 have only been run with mock data.
4. **Embedding model:** without an OpenAI key, `vector_store.py` falls back to a local 384-dimension model. Do not mix embedding models in one ChromaDB collection.
5. **Outdated tests:** three older tests fail against current interfaces and defaults: `test_tools.py` calculation_engine (`show_steps` parameter removed), `test_day3.py` vector filter (`filter` renamed to `metadata_filter`), and `test_day3.py` settings defaults (`use_stubs`).

---

## Architecture at a Glance

```
User Query
    │
    ▼
analyze_query              ← bank-sector ambiguity heuristic; generalized query analysis remains Day 10
    ├── if ambiguous: disambiguate_query → memory_precheck
    └── if clear: memory_precheck
    │
    ▼
memory_precheck            ← vector_db_search per company; hits (>= 0.85 similarity) load into gathered_data
    │
    ▼
plan                       ← Planner LLM, sees cache summary + episodic memory of past sessions
    │
    ▼
execute_step  ⟲            ← ReAct loop per plan step (max 20 tool calls, 15 iterations)
    │                         ContextManager compresses old traces at 70% of the context window
    ├── Tool dispatch (12 tools)
    └── Error handling: retry → fallback chain → circuit breaker → degrade   (wired into core)
    │
    ▼
synthesize                 ← synthesis engine: conflict resolution, narrative threading,
    │                         quantitative triangulation, sentiment-fact alignment
    ▼
verify → generate_report → evaluate
    │
    ▼
episodic.log_session       ← strategy log for future planners
```

**Key principles:** Memory First (check long-term memory before any external API call), source reliability weighting, and no fabrication (missing data is marked `[DATA UNAVAILABLE]` and disclosed).

---

## Repository Structure

```
Project1A-EyobKebede-AutonomousFinancialResearchAgent/
│
├── README.md
├── ERROR_LOG.md                       ✅ 7 deliberate errors identified (Day 1)
├── architecture_specification.md      ✅ moves to docs/…_final.md on Day 14
├── requirements.txt, .env.example
│
├── agent/
│   ├── core.py                        ✅ LangGraph StateGraph, ResearchState, tool dispatch
│   ├── prompts.py                     ✅ planner, executor, verifier, disambiguator prompts
│   ├── parser.py                      ✅ plan / ReAct / verification parsing
│   ├── error_handler.py               ✅ retry, backoff, degradation, failure injector
│   ├── fallback_chains.py             ✅ executor; shared by ToolRegistry and core
│   ├── circuit_breaker.py             ✅ per-tool circuit breaker
│   ├── query_analyzer.py              ⏳ generalized analysis, Day 10
│   └── disambiguation.py              ⏳ reusable module extraction; Challenge 6 path is wired in core.py
│
├── tools/
│   ├── schemas/                       ✅ 12 LLM-facing schemas, ALL_SCHEMAS, FALLBACK_CHAINS
│   ├── sec_edgar.py                   ✅ filing metadata + full filing text
│   ├── financial_api.py               ✅ FMP primary, Alpha Vantage fallback
│   ├── web_search.py                  ✅ Tavily primary, SerpAPI fallback
│   ├── news_sentiment.py              ✅ NewsAPI + VADER / TextBlob / keyword scoring
│   ├── company_profile.py             ✅ FMP /profile, /quote fallback
│   ├── earnings.py                    ✅ FMP transcripts
│   ├── peer_comparison.py             ✅ FMP peers + metric matrix
│   ├── calculator.py                  ✅ 9 calculation types, local
│   ├── fact_checker.py                ✅ contradicted claims and unverified memory writes blocked
│   ├── report_gen.py                  👤
│   └── tool_registry.py               👤
│
├── memory/
│   ├── vector_store.py                ✅ ChromaDB, cosine similarity, metadata filtering
│   ├── vector_db_tools.py             ✅ vector_db_search / vector_db_store tools
│   ├── context_manager.py             ✅ token budget, summarisation, chunking strategies
│   └── episodic.py                    ✅ JSONL + SQLite strategy log
│
├── synthesis/
│   ├── conflict_resolver.py           ✅ 6-step conflict resolution protocol
│   ├── narrative.py                   ✅ threading, triangulation, sentiment-fact alignment
│   └── engine.py                      ✅ orchestrator, wired into node_synthesize
│
├── evaluation/
│   ├── metrics.py                     ✅ 26 metrics across 5 categories (not yet wired to node_evaluate)
│   └── dashboard.py                   ⏳
│
├── config/                            settings and logging (Day 3)
├── tests/                             test_memory.py, test_challenges_1_2.py, test_day4_challenge1.py
├── results/                           challenge_1.md, challenge_2.md (mock mode), challenge_6.md; other challenges pending
└── docs/                              ⏳ Day 14
```

---

## Technology Stack

| Component | Technology | Notes |
|-----------|-----------|-------|
| Language | Python 3.11+ | |
| Agent framework | LangGraph | Explicit `StateGraph` over `ResearchState` |
| LLM | Anthropic Claude Sonnet 4 | Used by `agent/core.py` |
| Vector DB | ChromaDB (local, dev) | Pinecone planned for production |
| Embeddings | `text-embedding-3-small` (1536 dims) | Falls back to local `all-MiniLM-L6-v2` (384 dims) without an OpenAI key |
| Retry | stdlib exponential backoff | No tenacity dependency in the retry path |
| Episodic store | JSONL + SQLite (WAL) | `logs/episodic/` |

---

## Setup

### Prerequisites

- Python 3.11+
- API keys: Anthropic, Financial Modeling Prep, Tavily, NewsAPI. Optional: OpenAI (embeddings), SerpAPI and Alpha Vantage (fallbacks).

### Installation

```bash
git clone <your-repo-url>
cd Project1A-EyobKebede-AutonomousFinancialResearchAgent

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env            # then add your keys
```

Key names the code actually reads: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `FMP_API_KEY`, `TAVILY_API_KEY`, `SERPAPI_KEY`, `NEWSAPI_KEY`, `ALPHA_VANTAGE_KEY`.

> Free tiers are enough for development: FMP 250 req/day, Tavily 1000/month, NewsAPI 100/day. SEC EDGAR is free with no key.

### Run the tests

Run each file on its own:

```bash
python tests/test_memory.py
python tests/test_challenges_1_2.py            # mock mode without keys
source .env && python tests/test_challenges_1_2.py   # live mode (FMP + Anthropic keys present)
python tests/test_day4_challenge1.py
```

---

## The 12 Tools

| Tool | Source | Tier | Built | In `TOOL_DISPATCH` |
|------|--------|------|-------|--------------------|
| `sec_filing_search` | SEC EDGAR | 1 | ✅ | ✅ |
| `financial_data_api` | FMP, Alpha Vantage | 2 | ✅ | ✅ |
| `company_profile` | FMP | 2 | ✅ | ✅ |
| `peer_comparison` | FMP | 2 | ✅ | ✅ |
| `earnings_transcript` | FMP | 3 | ✅ | ✅ |
| `web_search` | Tavily, SerpAPI | 4 | ✅ | ✅ |
| `news_sentiment` | NewsAPI + local NLP | 4 | ✅ | ✅ |
| `calculation_engine` | local | n/a | ✅ | ✅ |
| `fact_checker` | multi-source | composite | ✅ | ✅ |
| `report_generator` | local template | n/a | 👤 | ✅ |
| `vector_db_search` | ChromaDB | n/a | ✅ | ✅ |
| `vector_db_store` | ChromaDB | n/a | ✅ | ✅ |

### Fallback chains (defined in `tools/schemas/__init__.py`)

| Primary | Fallbacks, in order |
|---------|---------------------|
| `sec_filing_search` | `vector_db_search`, `web_search` |
| `financial_data_api` | `sec_filing_search`, `vector_db_search` |
| `company_profile` | `financial_data_api`, `web_search`, `vector_db_search` |
| `earnings_transcript` | `web_search`, `vector_db_search` |
| `web_search` | `news_sentiment`, `vector_db_search` |
| `news_sentiment` | `web_search`, `vector_db_search` |
| `peer_comparison` | `web_search`, `financial_data_api` |

---

## Source Reliability Hierarchy

| Tier | Weight | Source | Used for |
|------|--------|--------|----------|
| 1 | 1.00 | SEC filings (10-K, 10-Q, 8-K) | Ground truth for numerical data |
| 2 | 0.90 | Financial data APIs | Structured metrics, historical series |
| 3 | 0.75 | Earnings call transcripts | Forward guidance, management tone |
| 4 | 0.60 | Major news (Reuters, Bloomberg, FT) | Recent events, market context |
| 5 | 0.20 | Social media, forums | Sentiment signals only, never factual claims |

> Tiers 4 and 5 are corrected from the project brief, which inverted them. See `ERROR_LOG.md`, Error 001.

---

## Error Handling and Degradation

- **Retry:** network and rate-limit errors retry with exponential backoff (rate limits use longer delays). Authentication and missing-key errors are never retried.
- **Fallbacks:** each external tool has at least two fallbacks. A fallback tool's parameters are translated from the primary's, and empty results count as failures.
- **Degradation:** if every tool in a chain fails, the section is marked `[DATA UNAVAILABLE]`, the other sections still complete, and the failure is disclosed in the report. Data is never invented to fill a gap.
- **Disclosure:** fallback use is reported with the substitute's tier and its limitations (for example, memory-sourced data may be stale).

---

## Design Constraints

| Constraint | Target |
|-----------|--------|
| Max tool calls per task | 20 |
| Max agent iterations | 15 |
| Max ReAct cycles per plan step | 3 |
| Target latency | under 5 min |
| Hallucination count | 0 |
| Tool efficiency | at least 70% |
| Error recovery rate | at least 90% |

---

## Error Detection Log

Seven deliberate factual errors were embedded in the project brief. All seven were identified and documented in `ERROR_LOG.md`:

| # | Location | Error | Severity |
|---|----------|-------|----------|
| 001 | A6.2 Source Hierarchy | Tiers 4 and 5 inverted | High |
| 002 | A5.2 Metric AB-4 | Multiply instead of divide | High |
| 003 | A7.3 SCAP | Wrong year (2007) and wrong act | Medium |
| 004 | C4.2 Indian Filing | Form 20-F is SEC, not MCA | Medium |
| 005 | C3.2 Hallucination % | 45-60% unsupported or implausible | Medium |
| 006 | E2.2 Embedding dims | `text-embedding-3-large` is not 1024 dims | Medium |
| 007 | B3.1 Scoring dims | "Five dimensions" but the table has four | Low |

---

## Commit Convention

```
Day-NN: Brief description - EyobKebede
```

Example: `Day-09: Error handler and fallback chains - EyobKebede`

---

## Implementation Notes

1. **AB-4 Memory Utilization** is `memory_hits / total_api_calls` (division, not multiplication). See `ERROR_LOG.md`, Error 002.
2. **`gathered_data` stores each tool's raw output with no wrapper.** Keys are `"{tool_name}_step{step_id}"`. `web_search` and `news_sentiment` carry no ticker, so synthesis matches them to a company through their `query` text.
3. **`metadata_filter`** (not `filter`) is the vector search filter argument, to avoid shadowing the Python builtin.
4. **`ContextManager` is created per `run_agent` call**, never shared across sessions.
5. **Graph order:** clear queries use `analyze_query → memory_precheck`; ambiguous queries first pass through `disambiguate_query`. Both paths reach planning only after the memory precheck.
6. **No investment recommendations.** The system prompts prohibit buy/sell/hold language. ARA-1 is an analysis tool only.

---

*ARA-1 Autonomous Financial Research Agent | Version 0.9 (Day 9 complete) | Author: Eyob Kebede*
