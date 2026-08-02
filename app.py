import streamlit as st

st.set_page_config(
    page_title="Local RAG Chatbot",
    page_icon="🤖"
)

st.title("🤖 Local RAG Chatbot")
st.caption("An AI assistant that understands, retrieves, and answers from your documents.")



try:
    from rag import get_context_and_sources, stream_answer
except FileNotFoundError as e:
    st.error(f"⚠️ {e}")
    st.stop()
except Exception as e:
    st.error(f"⚠️ Failed to initialize the RAG pipeline: {e}")
    st.stop()

USER_AVATAR = "👤"
AI_AVATAR = "🤖"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Render existing conversation ------------------------------------------
for msg in st.session_state.messages:
    avatar = USER_AVATAR if msg["role"] == "user" else AI_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📄 Sources ({len(msg['sources'])})"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['label']}**")
                    st.markdown(f"> {src['excerpt']}")
                    st.divider()

# --- Chat input --------------------------------------------------------------
question = st.chat_input("Ask a question about your documents...")

if question and question.strip():

    with st.chat_message("user", avatar=USER_AVATAR):
        st.write(question)
    st.session_state.messages.append({"role": "user", "content": question, "sources": None})

    with st.chat_message("assistant", avatar=AI_AVATAR):

        sources = []
        answer = ""
        try:
            with st.status("🔍 Retrieving relevant chunks...", expanded=True) as status:
                st.write("Rewriting question with chat history (if a follow-up)...")
                result = get_context_and_sources(question, st.session_state.chat_history)
                context = result["context"]
                sources = result["sources"]

                if result["standalone_question"] != question:
                    st.write(f"Standalone question: _{result['standalone_question']}_")

                st.write("Running BM25 keyword search + vector similarity search...")
                st.write(f"Reranked candidates → kept top {len(sources)} chunk(s) via cross-encoder.")

                if not context.strip():
                    status.update(label="⚠️ No relevant chunks found", state="error")
                else:
                    status.update(label="Context retrieved", state="complete")


            placeholder = st.empty()
            placeholder.markdown("🤖 _Generating answer..._")

            try:
                for token in stream_answer(question, context, st.session_state.chat_history):
                    answer += token
                    placeholder.markdown(answer + "▌")
            except Exception as e:
                answer += f"\n\n⚠️ Streaming interrupted: {e}"

            placeholder.markdown(answer if answer.strip() else "_(no response generated — check the status box above)_")

            if sources:
                with st.expander(f"📄 Sources ({len(sources)})"):
                    for src in sources:
                        st.markdown(f"**{src['label']}**")
                        st.markdown(f"> {src['excerpt']}")
                        st.divider()

        except Exception as e:
            answer = f"Something went wrong: {e}"
            st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    st.session_state.chat_history.append((question, answer))

if not st.session_state.messages:
    st.info("Ask a question below to get started. Make sure you've run `ingest.py` first.")

with st.sidebar:
    st.subheader("Options")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
