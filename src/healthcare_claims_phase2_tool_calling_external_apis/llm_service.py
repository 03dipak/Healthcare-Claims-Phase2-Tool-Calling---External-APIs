import json
from typing import List, Dict, Callable, Iterator

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from .tools.practice_tools import (
    TOOL_REGISTRY,
    execute_tool_calls,
    format_tool_result_as_answer,
)


class LLMService:
    def __init__(self, config: dict):
        self.config = config

    def _create_model(self):
        google_api_key = self.config.get("google_api_key")
        return init_chat_model(
            "gemini-2.5-flash",
            model_provider="google_genai",
            google_api_key=google_api_key,
        )

    def _build_llm_with_tools(self, model) -> Runnable:
        tools = list(TOOL_REGISTRY.values())
        if hasattr(model, "bind_tools"):
            # Attach retry logic to handle rate-limit spikes
            retry_model = model.with_retry(
                stop_after_attempt=3,
                wait_exponential_jitter=True,
            )
            return retry_model.bind_tools(tools)

        raise AttributeError("The selected model does not support tool binding")

    def stream_response(
        self,
        history: List[Dict[str, str]],
        patient_context: dict,
        callback: Callable[[str], None],
    ) -> Iterator[str]:
        model = self._create_model()
        llm_with_tools = self._build_llm_with_tools(model)
        messages = self.build_messages(history, patient_context)

        callback("starting response...")
        final_text = ""

        # Multi-turn tool execution loop (max 4 iterations)
        for _ in range(4):
            response = llm_with_tools.invoke(messages)
            messages.append(response)
            
            final_text = self._extract_text(response)

            # Check if model requested tool calls
            tool_calls = getattr(response, "tool_calls", None)
            if not tool_calls:
                break

            # Execute tools and append observations
            tool_messages = execute_tool_calls(response)
            messages.extend(tool_messages)

        if not final_text:
            final_text = self._fallback_text_from_tool_messages(messages)

        callback(final_text)
        yield final_text

    def _extract_text(self, message) -> str:
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict):
                    text_parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    text_parts.append(item)
            return "".join(text_parts)
        return str(content)

    def build_messages(
        self,
        history: List[Dict[str, str]],
        patient_context: dict,
    ) -> List[SystemMessage | HumanMessage | AIMessage]:
        # Build consolidated System Instruction
        sys_instruction = self._build_system_instruction(history)

        if self._should_include_patient_context(history):
            sys_instruction += (
                f"\n\nPatient Context Data: {patient_context}\n"
                "Use this information only if the user explicitly asks about the patient or claims."
            )

        messages: List[SystemMessage | HumanMessage | AIMessage] = [
            SystemMessage(content=sys_instruction)
        ]

        # Convert remaining chat history
        for item in history:
            role = item.get("role")
            content = item.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        return messages

    def _build_system_instruction(self, history: List[Dict[str, str]]) -> str:
        latest_user = next(
            (item["content"] for item in reversed(history) if item["role"] == "user"),
            "",
        )
        if any(keyword in latest_user.lower() for keyword in ["claim", "claims", "coverage", "billing", "status", "denial"]):
            return (
                "You are a helpful healthcare claims assistant. "
                "For claim questions, use the lookup_claim tool first and answer from the tool output. "
                "Do not say you do not have access to records when the tool is available. "
                "Only use ICD, CPT, or drug tools when the user explicitly asks for those details."
            )
        return (
            "You are a helpful healthcare claims assistant. "
            "Answer questions clearly and use tools when they are useful."
        )

    def _fallback_text_from_tool_messages(
        self, messages: List[SystemMessage | HumanMessage | AIMessage | ToolMessage]
    ) -> str:
        for message in reversed(messages):
            if not isinstance(message, ToolMessage):
                continue

            content = getattr(message, "content", "")
            if isinstance(content, str):
                try:
                    payload = json.loads(content)
                except json.JSONDecodeError:
                    payload = content
                if isinstance(payload, dict):
                    return format_tool_result_as_answer(payload)

        return "I processed your request using internal tools, but could not format a final response."

    def _should_include_patient_context(self, history: List[Dict[str, str]]) -> bool:
        latest_user = next(
            (item["content"] for item in reversed(history) if item["role"] == "user"),
            ""
        ).lower()

        patient_keywords = [
            "patient", "claim", "claims", "coverage", "billing", "invoice",
            "status", "authorization", "policy", "diagnosis", "treatment",
            "service date", "provider",
        ]

        return any(keyword in latest_user for keyword in patient_keywords)