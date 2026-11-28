"""
tests/test_tools.py
Project1A-EyobKebede-AutonomousFinancialResearchAgent

Synchronized test framework validating tool schema firewalls, routing logic,
circuit breaker interventions, and downstream stub data integrity.
"""
import unittest
from unittest.mock import patch
from agent.circuit_breaker import CircuitBreaker
from tools.tool_registry import ToolRegistry

# Import the actual tool functions to test them directly
from tools.sec_edgar import sec_filing_search
from tools.financial_api import financial_data_api
from tools.calculator import calculation_engine


class TestToolRegistryAndImplementations(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()

    # =========================================================================
    # PART 1: Tool Registry Core Infrastructure Tests
    # =========================================================================

    def test_registry_validation_pass(self):
        """Verifies valid parameters cleanly clear the JSON schema validation pass."""
        self.registry.tools["sec_filing_search"] = lambda **_: {
            "filing_text": "Annual filing content"
        }
        payload = {"ticker": "TSLA", "filing_type": "10-K"}
        response = self.registry.execute_with_fallback(
            "sec_filing_search", payload)
        self.assertEqual(response["status"], "success")

    def test_registry_validation_blocks_malformed_input(self):
        """Ensures invalid parameters are caught by the firewall before execution."""
        # Missing required parameter: 'ticker'
        invalid_payload = {"filing_type": "10-K"}
        # FIX: Changed .dispatch() to .execute_with_fallback()
        response = self.registry.execute_with_fallback(
            "sec_filing_search", invalid_payload)

        # FIX: Synced status string and error message matching tool_registry.py
        self.assertEqual(response["status"], "failed")
        self.assertIn("Schema validation failed", response["error"])

    def test_registry_fallback_automatic_routing(self):
        """Uses the shared fallback coordinator when the primary is unavailable."""
        del self.registry.tools["sec_filing_search"]
        self.registry.tools["vector_db_search"] = lambda **_: {
            "results_count": 1,
            "results": [{"content": "Cached filing content"}],
        }
        payload = {"ticker": "AAPL", "filing_type": "10-K"}
        response = self.registry.execute_with_fallback(
            "sec_filing_search", payload)

        self.assertEqual(response["status"], "recovered_via_fallback")
        self.assertEqual(response["source"], "vector_db_search")
        self.assertTrue(response["used_fallback"])

    def test_registry_circuit_breaker_tripping(self):
        """Failures recorded by the shared executor trip the registry's breaker."""
        breaker = CircuitBreaker(failure_threshold=3, reset_timeout_s=60)
        self.registry = ToolRegistry(circuit_breaker=breaker)
        primary_calls = 0

        def broken_mock_tool(**kwargs):
            nonlocal primary_calls
            primary_calls += 1
            raise RuntimeError("Network timeout simulation")

        self.registry.tools["financial_data_api"] = broken_mock_tool
        self.registry.tools["sec_filing_search"] = lambda **_: {
            "filing_text": "Fallback filing content"
        }
        payload = {
            "ticker": "AAPL",
            "statement_type": "income_statement",
            "period": "annual",
        }

        with patch("agent.error_handler.time.sleep"):
            for _ in range(3):
                self.registry.execute_with_fallback("financial_data_api", payload)
            response_after_open = self.registry.execute_with_fallback(
                "financial_data_api", payload
            )

        self.assertEqual(breaker.get_state("financial_data_api"), "OPEN")
        self.assertEqual(primary_calls, 9)
        self.assertEqual(response_after_open["source"], "sec_filing_search")

    # =========================================================================
    # PART 2: Explicit Tool Implementation Tests
    # =========================================================================

    def test_tool_implementation_sec_filing_search(self):
        """Test Case 1: Verifies data structure and keys returned by sec_filing_search stub."""
        result = sec_filing_search(
            ticker="MSFT", filing_type="10-K", section="Item 1A")

        self.assertIsInstance(result, dict)
        self.assertEqual(result["ticker"], "MSFT")
        self.assertEqual(result["filing_type"], "10-K")
        self.assertEqual(result["section_retrieved"], "Item 1A")
        self.assertIn("content", result)
        self.assertEqual(result["source_tier"], 1)

    def test_tool_implementation_financial_data_api(self):
        """Test Case 2: Verifies data structure and keys returned by financial_data_api stub."""
        result = financial_data_api(
            ticker="AAPL", statement_type="income_statement", period="annual")

        self.assertIsInstance(result, dict)
        self.assertEqual(result["ticker"], "AAPL")
        self.assertEqual(result["statement_type"], "income_statement")
        self.assertIsInstance(result["data"], list)
        self.assertTrue(len(result["data"]) > 0)

        first_row = result["data"][0]
        self.assertIn("revenue", first_row)
        self.assertIn("net_income", first_row)
        self.assertIn("eps", first_row)

    def test_tool_implementation_calculation_engine(self):
        """Test Case 3: DCF valuation returns a result whose steps reconcile."""
        inputs = {
            "free_cash_flow": 5000.0,
            "growth_rate_yr1_5": 0.05,
            "discount_rate": 0.08,
            "shares_outstanding": 1000,
        }
        result = calculation_engine(
            calculation_type="dcf_valuation", inputs=inputs, output_format="with_steps")

        self.assertIsInstance(result, dict)
        self.assertIsNone(result["error"])
        self.assertEqual(result["calculation_type"], "dcf_valuation")

        steps = result["steps"]
        # Intrinsic value = PV(years 1-5) + PV(years 6-10) + PV(terminal value)
        self.assertAlmostEqual(
            steps["pv_phase1_yr1_5"] + steps["pv_phase2_yr6_10"] + steps["pv_terminal_value"],
            result["result"],
            places=1,
        )
        self.assertAlmostEqual(
            steps["intrinsic_value_per_share"], result["result"] / 1000, places=2)

    def test_calculation_engine_rejects_discount_rate_below_terminal_growth(self):
        """A discount rate <= terminal growth makes the DCF undefined and must error."""
        result = calculation_engine(
            calculation_type="dcf_valuation",
            inputs={"free_cash_flow": 5000.0, "growth_rate_yr1_5": 0.05,
                    "discount_rate": 0.02, "terminal_growth": 0.03},
        )
        self.assertIsNone(result["result"])
        self.assertIn("discount_rate", result["error"])


if __name__ == "__main__":
    unittest.main()
