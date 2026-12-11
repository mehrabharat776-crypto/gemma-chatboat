import os
from typing import Iterable

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openrouter import ChatOpenRouter


load_dotenv()

DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it")
DEFAULT_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "LangChain Streamlit Chatbot")
DEFAULT_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501")


def build_messages(system_prompt: str) -> list:
    messages = [SystemMessage(content=system_prompt)]
    for item in st.session_state.chat_history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        else:
            messages.append(AIMessage(content=item["content"]))
    return messages


def make_llm(model_name: str, temperature: float, max_tokens: int) -> ChatOpenRouter:
    return ChatOpenRouter(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        app_title=DEFAULT_APP_NAME,
        app_url=DEFAULT_SITE_URL,
        streaming=True,
    )


def stream_text(llm: ChatOpenRouter, messages: list) -> Iterable[str]:
    for chunk in llm.stream(messages):
        content = getattr(chunk, "content", "")
        if isinstance(content, str) and content:
            yield content
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text", "")
                    if text:
                        yield text


def reset_chat() -> None:
    st.session_state.chat_history = []


st.set_page_config(page_title="Gemma 4 Chatbot", layout="wide")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("Gemma 4 Chatbot")
st.caption("Built with Streamlit + LangChain + OpenRouter")

with st.sidebar:
    st.header("Settings")
    model_name = st.text_input("Model", value=DEFAULT_MODEL)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
    max_tokens = st.slider("Max tokens", min_value=128, max_value=4096, value=1024, step=128)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful, accurate, and friendly AI assistant.",
        height=160,
    )
    st.button("Clear chat", on_click=reset_chat, use_container_width=True)

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    st.warning("OPENROUTER_API_KEY is missing. Add it to a local .env file before running the app.")
    st.code(
        "\n".join(
            [
                "OPENROUTER_API_KEY=your_openrouter_api_key_here",
                f"OPENROUTER_MODEL={DEFAULT_MODEL}",
                f"OPENROUTER_APP_NAME={DEFAULT_APP_NAME}",
                f"OPENROUTER_SITE_URL={DEFAULT_SITE_URL}",
            ]
        ),
        language="bash",
    )
    st.stop()

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_prompt = st.chat_input("Ask Gemma 4 anything...")
if user_prompt:
    st.session_state.chat_history.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        try:
            llm = make_llm(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
            response_text = st.write_stream(stream_text(llm, build_messages(system_prompt)))
        except Exception as exc:
            response_text = f"Request failed: {exc}"
            st.error(response_text)

    st.session_state.chat_history.append({"role": "assistant", "content": response_text})
