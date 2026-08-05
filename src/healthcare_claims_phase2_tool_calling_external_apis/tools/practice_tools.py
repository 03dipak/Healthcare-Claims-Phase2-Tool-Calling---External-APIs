import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool


@tool
def lookup_claim(claim_id: str) -> dict:
    """
    Look up a healthcare claim by its claim ID and return its status,
    denial reason, billed amount, and associated CPT/ICD codes.
    Use this when the user asks about a specific claim's status or denial reason.

    Args:
        claim_id: The claim identifier, e.g. "CLM-1042".

    Returns:
        A dict with keys: claim_id, status, denial_reason, billed_amount,
        cpt_codes, icd_codes. If the claim_id is not found, returns
        {"error": "claim not found", "claim_id": claim_id}.
    """
    claims = {
        "CLM-1001": {
            "claim_id": "CLM-1001",
            "status": "Denied",
            "denial_reason": "Missing supporting documentation",
            "billed_amount": 1500.0,
            "cpt_codes": ["85025"],
            "icd_codes": ["E11.9"],
        },
        "CLM-1042": {
            "claim_id": "CLM-1042",
            "status": "Denied",
            "denial_reason": "Incorrect diagnosis code",
            "billed_amount": 1250.0,
            "cpt_codes": ["85025"],
            "icd_codes": ["E11.9"],
        },
        "CLM-1044": {
            "claim_id": "CLM-1044",
            "status": "Approved",
            "denial_reason": None,
            "billed_amount": 1000.0,
            "cpt_codes": ["80053"],
            "icd_codes": ["Z00.00"],
        },
    }

    return claims.get(claim_id, {"error": "claim not found", "claim_id": claim_id})


@tool
def lookup_icd_code(code: str) -> dict:
    """
    Look up an ICD code and return its description.
    Use this when the user asks for an ICD code description.
    """
    icd_lookup = {
        "E11.9": {
            "code": "E11.9",
            "description": "Type 2 diabetes mellitus without complications",
        },
        "Z00.00": {
            "code": "Z00.00",
            "description": "Encounter for general adult medical examination without abnormal findings",
        },
    }

    return icd_lookup.get(code, {"error": "code not found", "code": code})


@tool
def lookup_cpt_code(code: str) -> dict:
    """
    Look up a CPT code and return its description.
    Use this when the user asks for a CPT code or procedure description.
    """
    cpt_lookup = {
        "85025": {
            "code": "85025",
            "description": "Complete blood count (CBC) with automated differential WBC count",
        },
        "80053": {
            "code": "80053",
            "description": "Comprehensive metabolic panel",
        },
    }

    return cpt_lookup.get(code, {"error": "code not found", "code": code})


@tool
def check_drug_interaction(drug_a: str, drug_b: str) -> dict:
    """
    Check whether two drugs may interact.
    Use this when the user asks if two medications interact.
    """
    interactions = {
        ("aspirin", "warfarin"): {
            "severity": "High",
            "description": "Aspirin may increase bleeding risk when combined with warfarin.",
        },
        ("ibuprofen", "warfarin"): {
            "severity": "Moderate",
            "description": "Ibuprofen may increase bleeding risk when combined with warfarin.",
        },
    }

    key = (drug_a.lower(), drug_b.lower())
    return interactions.get(
        key,
        {
            "severity": "Unknown",
            "description": "No known interaction found in this simple example.",
        },
    )


TOOL_REGISTRY = {
    "lookup_claim": lookup_claim,
    "lookup_icd_code": lookup_icd_code,
    "lookup_cpt_code": lookup_cpt_code,
    "check_drug_interaction": check_drug_interaction,
}


def build_ai_tool_call_message(user_message: str) -> AIMessage:
    """Create an AIMessage that requests a tool call for a simple practice prompt."""
    content = (user_message or "").lower()

    if "claim" in content:
        claim_id = "CLM-1042" if "1042" in content else "CLM-1001"
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_claim",
                    "args": {"claim_id": claim_id},
                    "id": "call_claim",
                    "type": "tool_call",
                }
            ],
        )

    if "icd" in content or "diagnosis" in content:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_icd_code",
                    "args": {"code": "E11.9"},
                    "id": "call_icd",
                    "type": "tool_call",
                }
            ],
        )

    if "cpt" in content or "blood count" in content:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_cpt_code",
                    "args": {"code": "85025"},
                    "id": "call_cpt",
                    "type": "tool_call",
                }
            ],
        )

    if "drug" in content or "interaction" in content:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "check_drug_interaction",
                    "args": {"drug_a": "aspirin", "drug_b": "warfarin"},
                    "id": "call_drug",
                    "type": "tool_call",
                }
            ],
        )

    return AIMessage(content="I can help with that.")


def execute_tool_calls(ai_message: AIMessage) -> list[ToolMessage]:
    """Execute each requested tool call and return matching ToolMessage objects."""
    tool_messages: list[ToolMessage] = []
    for tool_call in ai_message.tool_calls or []:
        name = tool_call.get("name")
        args = tool_call.get("args", {}) or {}
        tool_id = tool_call.get("id", "call_unknown")

        tool_fn = TOOL_REGISTRY.get(name)
        if tool_fn is None:
            content = json.dumps({"error": f"tool not found: {name}"})
            tool_messages.append(ToolMessage(content=content, tool_call_id=tool_id))
            continue

        try:
            result = tool_fn.invoke(args)
        except Exception as exc:  # pragma: no cover - defensive for practice notebook
            result = {"error": str(exc)}

        tool_messages.append(ToolMessage(content=json.dumps(result), tool_call_id=tool_id))

    return tool_messages


def format_tool_result_as_answer(tool_result: dict) -> str:
    """Turn a tool result into a simple natural-language answer."""
    if isinstance(tool_result, dict) and tool_result.get("error"):
        return f"The tool returned an error: {tool_result['error']}"

    if tool_result.get("status") == "Denied":
        return (
            f"Claim {tool_result['claim_id']} was denied because: "
            f"{tool_result.get('denial_reason', 'unknown reason')}"
        )

    if tool_result.get("status"):
        return f"Claim {tool_result['claim_id']} has status: {tool_result['status']}"

    if tool_result.get("description"):
        return f"Description: {tool_result['description']}"

    if tool_result.get("severity"):
        return (
            f"The drugs may interact with severity {tool_result['severity']}: "
            f"{tool_result['description']}"
        )

    return "The tool returned a result."


def run_practice_tool_call_loop(user_message: str) -> dict:
    """Simulate the main Phase 2 flow: HumanMessage -> AIMessage(tool call) -> ToolMessage -> final answer."""
    human_message = HumanMessage(content=user_message)
    ai_message = build_ai_tool_call_message(user_message)
    tool_messages = execute_tool_calls(ai_message)
    tool_result = json.loads(tool_messages[0].content) if tool_messages else {}
    final_answer = format_tool_result_as_answer(tool_result)

    return {
        "human_message": human_message.content,
        "ai_message": ai_message,
        "tool_messages": tool_messages,
        "tool_result": tool_result,
        "final_answer": final_answer,
    }
