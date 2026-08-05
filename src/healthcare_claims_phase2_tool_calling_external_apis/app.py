import streamlit as st
from .config import load_config
from .conversation_manager import ConversationManager
from .llm_service import LLMService
from .patient_context import get_patient_context
from .usage_logger import UsageLogger

def _render_chat_history(history: list[dict]) -> None:
    for message in history:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        with st.chat_message(role):
            st.write(message.get("content", ""))


def run_app() -> None:
    st.set_page_config(page_title="Healthcare Claims Chat", layout="wide")
    config = load_config()
    patient_context = get_patient_context()
    chat = ConversationManager()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = chat.initial_history()

    st.title("Healthcare Claims Foundation Chat")
    st.markdown("A minimal chat app with explicit state, grounding context, stream output, and cost tracking.")

    _render_chat_history(st.session_state.chat_history)

    user_input = st.chat_input("Ask about the patient or claims")
    if user_input:
        llm = LLMService(config)
        usage = UsageLogger()
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            stream = llm.stream_response(
                st.session_state.chat_history,
                patient_context,
                callback=usage.stream_callback
            )
            for chunk in stream:
                st.write(chunk)

        st.session_state.chat_history.append({"role": "assistant", "content": usage.final_response})
        usage.log(st.session_state.chat_history)

    st.sidebar.header("Patient Context")
    st.sidebar.json(patient_context)
    st.sidebar.header("Conversation State")
    st.sidebar.write(st.session_state.chat_history)