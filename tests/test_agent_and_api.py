"""Unit and integration tests for the HeliosGrid ADK agent tools and FastAPI server."""

import sys
import types
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


def _install_adk_stub_if_missing() -> None:
    """Provide a minimal google.adk.agents.LlmAgent stub when google-adk is not installed."""
    if "google.adk.agents" in sys.modules:
        return
    try:
        import google.adk.agents  # noqa: F401
        return
    except ImportError:
        pass

    google_mod = sys.modules.setdefault("google", types.ModuleType("google"))
    adk_mod = sys.modules.setdefault("google.adk", types.ModuleType("google.adk"))
    agents_mod = types.ModuleType("google.adk.agents")

    class StubLlmAgent:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    agents_mod.LlmAgent = StubLlmAgent
    adk_mod.agents = agents_mod
    google_mod.adk = adk_mod
    sys.modules["google.adk.agents"] = agents_mod


_install_adk_stub_if_missing()

from helios_agent.agent import (  # noqa: E402
    calculate_solar_kw_india,
    estimate_solar_savings,
    recommend_financing,
    root_agent,
    search_kb,
)
import server  # noqa: E402


def test_root_agent_configuration() -> None:
    assert root_agent.name == "heliosgrid_assistant"
    assert root_agent.model == "gemini-3.5-flash-lite"
    assert len(root_agent.tools) == 4


def test_calculate_solar_kw_india_benchmark_example() -> None:
    result = calculate_solar_kw_india(monthly_bill_inr=4500.0, tariff_rate_inr=8.0)
    assert result["status"] == "ok"
    steps = result["steps"]
    assert steps["3_monthly_units_kwh"] == 562.5
    assert steps["4_daily_units_kwh"] == 18.75
    assert steps["7_required_system_size_kw"] == 4.69
    assert steps["7_recommended_rounded_kw"] == 5
    assert steps["8_estimated_roof_area_sqft"] == 500


def test_search_kb_finds_warranty_and_financing() -> None:
    warranty_result = search_kb("warranty EcoCare")
    assert warranty_result["status"] == "ok"
    assert len(warranty_result["matches"]) > 0
    assert any(m["source"] == "warranty.md" for m in warranty_result["matches"])

    financing_result = search_kb("loan lease cash")
    assert financing_result["status"] == "ok"
    assert any(m["source"] == "financing.md" for m in financing_result["matches"])


def test_estimate_solar_savings_valid_and_invalid() -> None:
    est = estimate_solar_savings(200.0)
    assert est["status"] == "ok"
    assert est["recommended_system_kw"] == 8.4
    assert est["estimated_monthly_savings_usd"] == 180.0
    assert est["demo_loan_monthly_usd"] > 0

    invalid = estimate_solar_savings(0)
    assert invalid["status"] == "error"


def test_recommend_financing_plans() -> None:
    cash = recommend_financing("max_savings", has_upfront_cash=True)
    assert cash["recommended_plan"] == "Cash Purchase"

    lease = recommend_financing("lowest_monthly", wants_ownership=False)
    assert lease["recommended_plan"] == "Fixed Solar Lease"

    loan = recommend_financing("zero_down", wants_ownership=True, has_upfront_cash=False)
    assert loan["recommended_plan"] == "Solar Loan ($0 Down)"


def test_api_health_and_static_pages() -> None:
    client = TestClient(server.app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    for path in ("/", "/pricing.html", "/styleguide.html", "/chat-widget.js", "/tokens.css"):
        res = client.get(path)
        assert res.status_code == 200


def test_api_chat_empty_message_returns_400() -> None:
    client = TestClient(server.app)
    res = client.post("/api/chat", json={"message": "   "})
    assert res.status_code == 400
    assert "error" in res.json()


def test_api_chat_with_mocked_adk_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSessionService:
        def __init__(self) -> None:
            self.sessions = {}

        async def get_session(self, app_name: str, user_id: str, session_id: str):
            return self.sessions.get(session_id)

        async def create_session(self, app_name: str, user_id: str, session_id: str):
            self.sessions[session_id] = {"id": session_id}
            return self.sessions[session_id]

    class FakeRunner:
        async def run_async(self, user_id: str, session_id: str, new_message):
            event = SimpleNamespace(
                is_final_response=lambda: True,
                content=SimpleNamespace(parts=[SimpleNamespace(text="Solar Loan starts at $119/mo (demo).")]),
            )
            yield event

    class FakeTypes:
        class Content:
            def __init__(self, role, parts):
                self.role = role
                self.parts = parts

        class Part:
            @staticmethod
            def from_text(text: str):
                return SimpleNamespace(text=text)

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(server, "session_service", FakeSessionService())
    monkeypatch.setattr(server, "runner", FakeRunner())
    monkeypatch.setattr(server, "genai_types", FakeTypes)

    client = TestClient(server.app)
    res = client.post("/api/chat", json={"message": "Compare financing plans"})
    assert res.status_code == 200
    body = res.json()
    assert body["session_id"]
    assert "Solar Loan" in body["reply"]


def test_api_analyze_bill_rejects_unsupported_file() -> None:
    client = TestClient(server.app)
    res = client.post(
        "/api/analyze-bill",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["error"]


def test_api_analyze_bill_pdf_with_mocked_adk_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSessionService:
        def __init__(self) -> None:
            self.sessions = {}

        async def get_session(self, app_name: str, user_id: str, session_id: str):
            return self.sessions.get(session_id)

        async def create_session(self, app_name: str, user_id: str, session_id: str):
            self.sessions[session_id] = {"id": session_id}
            return self.sessions[session_id]

    class FakeRunner:
        async def run_async(self, user_id: str, session_id: str, new_message):
            event = SimpleNamespace(
                is_final_response=lambda: True,
                content=SimpleNamespace(parts=[SimpleNamespace(text="Recommended system size: 5 kW (~500 sq. ft.).")]),
            )
            yield event

    class FakeTypes:
        class Content:
            def __init__(self, role, parts):
                self.role = role
                self.parts = parts

        class Part:
            @staticmethod
            def from_text(text: str):
                return SimpleNamespace(text=text)

            @staticmethod
            def from_bytes(data: bytes, mime_type: str):
                return SimpleNamespace(data=data, mime_type=mime_type)

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(server, "session_service", FakeSessionService())
    monkeypatch.setattr(server, "runner", FakeRunner())
    monkeypatch.setattr(server, "genai_types", FakeTypes)

    client = TestClient(server.app)
    res = client.post(
        "/api/analyze-bill",
        files={"file": ("bill.pdf", b"%PDF-1.4 demo bill", "application/pdf")},
        data={"message": "Karnataka"},
    )
    assert res.status_code == 200
    assert "5 kW" in res.json()["reply"]
