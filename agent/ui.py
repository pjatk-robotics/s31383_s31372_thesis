import time
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from agent_model import agent

st.markdown(
    """
    <style>
    .stChatMessage {
        border-radius: 12px;
        padding: 10px 15px;
        margin-bottom: 10px;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


if "agent" not in st.session_state:
    st.session_state.agent = agent

agent = st.session_state.agent


def stream_text(text: str, delay: float = 0.015):
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


with st.sidebar:
    st.title("⚙️ Agent Panel")
    st.markdown("Agent is ready to work. Ask a question.")
    st.divider()

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Connection status: 🟢 Active")


st.title("🤖 AI Agent")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! How can I help you?",
        }
    ]

for msg in st.session_state.messages:
    avatar = "🤖" if msg["role"] == "assistant" else "🧑‍💻"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

if prompt := st.chat_input("Write a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.status(
            "Agent analyzing question...", expanded=True
        ) as status:
            st.write("🔍 Looking for tools...")

            try:
                lc_messages = [
                    HumanMessage(content=m["content"])
                    if m["role"] == "user"
                    else AIMessage(content=m["content"])
                    for m in st.session_state.messages
                ]

                result = agent.invoke({"messages": lc_messages})
                response = result["messages"][-1].content

                st.write("✨ Generating an answer...")
                status.update(
                    label="Ready!", state="complete", expanded=False
                )
            except Exception as e:
                status.update(
                    label="Error occurred", state="error", expanded=True
                )
                st.error(f"Error: {e}")
                st.stop()

        st.write_stream(stream_text(response))

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )