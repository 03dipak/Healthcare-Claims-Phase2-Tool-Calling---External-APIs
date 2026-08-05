from langchain_core.messages import HumanMessage

from healthcare_claims_phase2_tool_calling_external_apis.llm_service import LLMService
from healthcare_claims_phase2_tool_calling_external_apis.tools.practice_tools import (
    lookup_claim,
    lookup_cpt_code,
    lookup_icd_code,
    check_drug_interaction,
    build_ai_tool_call_message,
    execute_tool_calls,
    format_tool_result_as_answer,
    run_practice_tool_call_loop,
)
from healthcare_claims_phase2_tool_calling_external_apis.tools import run_practice_tool_call_loop


def test_lookup_claim_returns_denial_reason():
    result = lookup_claim.invoke({"claim_id": "CLM-1001"})
    assert result["status"] == "Denied"
    assert result["denial_reason"] == "Missing supporting documentation"


def test_lookup_icd_code_returns_description():
    result = lookup_icd_code.invoke({"code": "E11.9"})
    assert result["description"] == "Type 2 diabetes mellitus without complications"


def test_lookup_cpt_code_returns_description():
    result = lookup_cpt_code.invoke({"code": "85025"})
    assert result["description"].startswith("Complete blood count")


def test_check_drug_interaction_returns_warning():
    result = check_drug_interaction.invoke({"drug_a": "aspirin", "drug_b": "warfarin"})
    assert result["severity"] == "High"


def test_run_practice_tool_call_loop_routes_claim_question():
    result = run_practice_tool_call_loop("Why was claim CLM-1001 denied?")
    assert result["tool_result"]["status"] == "Denied"
    assert result["tool_result"]["claim_id"] == "CLM-1001"


def test_practice_tool_call_loop_builds_tool_call_and_final_answer():
    result = run_practice_tool_call_loop("Why was claim CLM-1042 denied?")
    assert result["tool_result"]["claim_id"] == "CLM-1042"
    assert "denied because" in result["final_answer"].lower()


def test_llm_service_binds_tools_without_langchain_compat_import():
    class FakeModel:
        def __init__(self):
            self.bound_tools = None

        def bind_tools(self, tools):
            self.bound_tools = tools
            return {"bound": True, "tools": tools}

    service = LLMService({"google_api_key": "test-key"})
    fake_model = FakeModel()

    result = service._build_llm_with_tools(fake_model)

    assert result["bound"] is True
    assert len(result["tools"]) == 4
