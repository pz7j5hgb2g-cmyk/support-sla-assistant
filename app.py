from pathlib import Path
import streamlit as st

from config import load_config
from rag.embeddings import EmbeddingError
from rag.generator import GenerationError
from rag.ingestion import IngestionError
from rag.pipeline import RAGPipeline

SAMPLE_DIR = Path(__file__).parent / "data" / "sample_docs"


def get_secret_key() -> str | None:
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return str(st.secrets["OPENAI_API_KEY"])
    except Exception:
        pass
    return None


def init_pipeline(api_key: str, chat_model: str, embed_model: str, top_k: int) -> RAGPipeline:
    key_signature = f"{api_key[:8]}::{chat_model}::{embed_model}::{top_k}"
    if (
        "rag_pipeline" not in st.session_state
        or st.session_state.get("pipeline_signature") != key_signature
    ):
        pipeline = RAGPipeline(
            api_key=api_key,
            chat_model=chat_model,
            embed_model=embed_model,
            top_k=top_k,
        )
        pipeline.load_sample_directory(SAMPLE_DIR)
        st.session_state["rag_pipeline"] = pipeline
        st.session_state["pipeline_signature"] = key_signature
        st.session_state["chat_history"] = []
    return st.session_state["rag_pipeline"]


def main() -> None:
    st.set_page_config(
        page_title="Support & SLA Knowledge Assistant",
        page_icon="💬",
        layout="wide",
    )

    st.title("Support & SLA Knowledge Assistant")
    st.caption(
        "Grounded answers with source citations for customer support agents querying "
        "SLAs, refund rules, and escalation runbooks."
    )

    cfg = load_config(secret_key_fallback=get_secret_key())

    with st.sidebar:
        st.header("Configuration")
        manual_key = st.text_input(
            "OpenAI API Key (optional if set in env/secrets)",
            type="password",
            help="Leave blank if OPENAI_API_KEY is configured in your environment or Streamlit secrets.",
        )
        active_key = (manual_key or "").strip() or cfg.openai_api_key
        chat_model = st.text_input("Chat Model", value=cfg.chat_model)
        embed_model = st.text_input("Embeddings Model", value=cfg.embed_model)
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=cfg.top_k)

        if st.button("Load Sample Policy Doc", use_container_width=True):
            if not active_key:
                st.error("Set OPENAI_API_KEY first.")
            else:
                pipe = init_pipeline(active_key, chat_model, embed_model, top_k)
                loaded = pipe.load_sample_directory(SAMPLE_DIR)
                st.success(f"Loaded sample docs: {', '.join(loaded) if loaded else 'none'}")

    if not active_key:
        st.warning(
            "No OpenAI API key found. Set `OPENAI_API_KEY` in your `.env` file, "
            "Streamlit Cloud Secrets, or enter one in the sidebar to run queries."
        )
        st.stop()

    try:
        pipeline = init_pipeline(active_key, chat_model, embed_model, top_k)
    except (EmbeddingError, GenerationError) as exc:
        st.error(f"Initialization failed: {exc}")
        st.stop()

    doc_tab, chat_tab = st.tabs(["Document Management", "Agent Chat"])

    with doc_tab:
        st.subheader("Upload or Manage Knowledge Base Documents")
        uploaded_files = st.file_uploader(
            "Upload support policies, runbooks, or FAQs (.txt, .md, .pdf)",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            for uploaded in uploaded_files:
                try:
                    record = pipeline.ingest_bytes(uploaded.name, uploaded.getvalue())
                    st.success(
                        f"Indexed **{record.name}** ({len(record.chunks)} chunks, {record.char_count} chars)."
                    )
                except IngestionError as exc:
                    st.error(str(exc))
                except EmbeddingError as exc:
                    st.error(f"Embedding error for '{uploaded.name}': {exc}")

        st.divider()
        st.subheader("Active Documents in Index")
        if not pipeline.store.documents:
            st.info("No documents currently loaded. Upload a file or click 'Load Sample Policy Doc'.")
        else:
            st.write(
                f"**Documents:** {len(pipeline.store.documents)} | "
                f"**Total Indexed Chunks:** {pipeline.index.size}"
            )
            for doc_name, record in list(pipeline.store.documents.items()):
                col1, col2, col3 = st.columns([4, 2, 1])
                with col1:
                    st.write(f"**{doc_name}**")
                with col2:
                    st.write(f"{len(record.chunks)} chunks")
                with col3:
                    if st.button("Remove", key=f"rm_{doc_name}"):
                        pipeline.remove_document(doc_name)
                        st.rerun()

    with chat_tab:
        st.subheader("Ask a Policy or Troubleshooting Question")
        st.markdown(
            "Try asking: *What is the P1 resolution SLA for Growth vs. Enterprise plans?* "
            "or *Can we refund a monthly plan 20 days after billing?*"
        )

        if pipeline.index.size == 0:
            st.info("Upload at least one document in **Document Management** before asking questions.")

        for turn in st.session_state.get("chat_history", []):
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                st.write(turn["answer"])
                if turn["sources"]:
                    with st.expander("Retrieved Sources & Chunks"):
                        for src in turn["sources"]:
                            st.markdown(
                                f"**{src.chunk.source_name}** — Chunk `{src.chunk.chunk_index}` "
                                f"(similarity: `{src.score:.3f}`)"
                            )
                            st.caption(src.chunk.text)

        prompt = st.chat_input("Ask a question about loaded support documents...")
        if prompt:
            with st.chat_message("user"):
                st.write(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching documents and generating response..."):
                    try:
                        res = pipeline.ask(prompt)
                        st.write(res.answer)
                        if res.sources:
                            with st.expander("Retrieved Sources & Chunks"):
                                for src in res.sources:
                                    st.markdown(
                                        f"**{src.chunk.source_name}** — Chunk `{src.chunk.chunk_index}` "
                                        f"(similarity: `{src.score:.3f}`)"
                                    )
                                    st.caption(src.chunk.text)
                        st.session_state["chat_history"].append(
                            {
                                "question": prompt,
                                "answer": res.answer,
                                "sources": res.sources,
                            }
                        )
                    except (EmbeddingError, GenerationError) as exc:
                        st.error(str(exc))


if __name__ == "__main__":
    main()
