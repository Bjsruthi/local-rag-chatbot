import logging

import streamlit as st

st.set_page_config(page_title="Local RAG Chatbot", page_icon="🤖")

st.title("🤖 Local RAG Chatbot")
st.caption(
    "An AI assistant that understands, retrieves, and answers from your documents."
)


try:
    from rag import get_context_and_sources, get_pipeline, stream_answer

    pipeline = get_pipeline()
except FileNotFoundError as e:
    st.error(f"⚠️ {e}")
    st.stop()
except Exception as e:
    logging.getLogger(__name__).debug("Pipeline initialization failed", exc_info=True)
    st.error(
        f"⚠️ Check your configuration, index and reranker availability ({type(e).__name__})."
    )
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
    st.session_state.messages.append(
        {"role": "user", "content": question, "sources": None}
    )

    with st.chat_message("assistant", avatar=AI_AVATAR):
        sources = []
        answer = ""
        completed = False
        try:
            with st.status("🔍 Retrieving relevant chunks...", expanded=True) as status:
                st.write("Rewriting question with chat history (if a follow-up)...")
                result = get_context_and_sources(
                    question, st.session_state.chat_history, pipeline=pipeline
                )
                context = result["context"]
                sources = result["sources"]

                if result["standalone_question"] != question:
                    st.write(f"Standalone question: _{result['standalone_question']}_")

                st.write("Running BM25 keyword search + vector similarity search...")
                st.write(
                    f"Reranked candidates → kept top {len(sources)} chunk(s) via cross-encoder."
                )

                if not context.strip():
                    status.update(label="⚠️ No relevant chunks found", state="error")
                else:
                    status.update(label="Context retrieved", state="complete")

            placeholder = st.empty()
            placeholder.markdown("🤖 _Generating answer..._")

            try:
                for token in stream_answer(
                    question, context, st.session_state.chat_history, pipeline=pipeline
                ):
                    answer += token
                    placeholder.markdown(answer + "▌")
                completed = bool(answer.strip())
            except Exception:
                logging.getLogger(__name__).debug("Generation failed", exc_info=True)
                answer += "\n\n⚠️ Streaming interrupted. Check Ollama and the configured model."

            placeholder.markdown(
                answer
                if answer.strip()
                else "_(no response generated — check the status box above)_"
            )

            if sources:
                with st.expander(f"📄 Sources ({len(sources)})"):
                    for src in sources:
                        st.markdown(f"**{src['label']}**")
                        st.markdown(f"> {src['excerpt']}")
                        st.divider()

        except Exception:
            logging.getLogger(__name__).debug("Retrieval failed", exc_info=True)
            completed = False
            answer = "Retrieval failed. Check the index, Ollama connection and models."
            st.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    if completed:
        st.session_state.chat_history.append((question, answer))

if not st.session_state.messages:
    st.info(
        "Ask a question below to get started. Make sure you've run `ingest.py` first."
    )

with st.sidebar:
    st.subheader("Options")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
