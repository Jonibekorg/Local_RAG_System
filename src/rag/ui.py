"""Gradio UI: upload → Build index → ask → answer + sources."""


def _sources_md(res):
    if not res["sources"]:
        return "_No sources._"
    out = []
    for s in res["sources"]:
        rr = f" · rerank **{s['rerank']:.3f}**" if s["rerank"] is not None else ""
        head = f" · _{s['heading']}_" if s["heading"] else ""
        cited = " · ✅ cited" if s["cited"] else ""
        body = s["text"].replace("\n", "\n> ")
        out.append(f"**[{s['rank']}] {s['file']}**{head} · cosine **{s['score']:.3f}**{rr}{cited}\n\n> {body}\n")
    return "\n---\n".join(out)


def build_ui(rag, where="on this machine"):
    """Create (but do not launch) the Gradio app for a RAG instance. `where` is shown in the header."""
    import gradio as gr

    def index_status():
        st = rag.store
        if st.size == 0:
            return "**Index is empty.** Upload .docx files and click **Build index**."
        demo_note = " _(demo document — not saved)_" if rag.using_demo else ""
        return (f"**{st.size} chunks** from **{len(st.files)} file(s)**: {', '.join(st.file_names())}{demo_note}  \n"
                f"Embedder `{rag.embedder.name}` · LLM `{rag.llm.name}`")

    def ui_build(file_paths):
        if not file_paths:
            return "⚠️ Choose at least one .docx file first.", index_status()
        paths = [p if isinstance(p, str) else p.name for p in file_paths]
        note = rag.drop_demo()                 # never mix the demo into (and save it with) real files
        log = rag.ingest_files(paths, save=True)
        return (f"{note}\n{log}" if note else log), index_status()

    def ui_reset():
        return rag.reset(), index_status()

    def ui_save():
        return rag.save(), index_status()

    def ui_load():
        return rag.load_saved(), index_status()

    def ui_ask(question, top_k, use_rr):
        res = rag.answer(question, int(top_k), bool(use_rr))
        meta = f"\n\n<sub>{res['meta']}</sub>" if res["meta"] else ""
        return res["answer"] + meta, _sources_md(res)

    label = rag.storage_label
    with gr.Blocks(title="Local RAG · .docx", theme=gr.themes.Soft()) as demo:
        if getattr(rag.llm, "is_remote", False):
            how = (f"Search runs {where} (`{rag.embedder.name}` + FAISS); answers are written by "
                   f"`{rag.llm.name}` through an API, so the retrieved passages are sent to that provider. ")
        else:
            how = f"Everything runs {where}: `{rag.embedder.name}` + FAISS + `{rag.llm.name}` (4-bit, greedy). "
        gr.Markdown(f"## 📄 RAG over your .docx files\n{how}Answers come only from your documents.")
        with gr.Row():
            with gr.Column(scale=1):
                files_in = gr.File(label="1 · Upload .docx files", file_count="multiple",
                                   file_types=[".docx"], type="filepath")
                build_btn = gr.Button("Build index", variant="primary")
                with gr.Row():
                    save_btn = gr.Button(f"💾 Save to {label}", size="sm")
                    load_btn = gr.Button(f"📂 Load from {label}", size="sm")
                    reset_btn = gr.Button("🗑️ Reset index", size="sm")
                log_box = gr.Textbox(label="Log", lines=8, interactive=False)
                status_md = gr.Markdown(index_status())
            with gr.Column(scale=2):
                q_box = gr.Textbox(label="2 · Your question (English / Русский / O‘zbek)", lines=2,
                                   placeholder="e.g. How many vacation days do employees get?")
                with gr.Row():
                    topk_sl = gr.Slider(1, 20, value=rag.cfg["TOP_K"], step=1, label="top-k")
                    rr_cb = gr.Checkbox(value=rag.cfg["USE_RERANKER"], label="Use reranker (bge-reranker-v2-m3)")
                ask_btn = gr.Button("Ask", variant="primary")
                gr.Markdown("### Answer")
                answer_md = gr.Markdown()
                gr.Markdown("### Sources used")
                sources_box = gr.Markdown()

        # One shared concurrency group: build/reset/save/load and ask run strictly one at a time, so the
        # index is never swapped or extended mid-search and two jobs never share the GPU.
        one_at_a_time = dict(concurrency_id="rag", concurrency_limit=1)
        build_btn.click(ui_build, [files_in], [log_box, status_md], **one_at_a_time)
        reset_btn.click(ui_reset, None, [log_box, status_md], **one_at_a_time)
        save_btn.click(ui_save, None, [log_box, status_md], **one_at_a_time)
        load_btn.click(ui_load, None, [log_box, status_md], **one_at_a_time)
        ask_btn.click(ui_ask, [q_box, topk_sl, rr_cb], [answer_md, sources_box], **one_at_a_time)
        q_box.submit(ui_ask, [q_box, topk_sl, rr_cb], [answer_md, sources_box], **one_at_a_time)
    return demo


def parse_auth(value):
    """'user:password' → ('user', 'password'); empty → None."""
    if not value:
        return None
    user, sep, password = value.partition(":")
    if not (user and sep and password):
        raise ValueError("auth must look like 'user:password'")
    return user, password


def launch_ui(rag, share=False, where="on this machine", auth=None):
    """auth: ('user', 'password') or None. With share=True anyone who has the gradio.live link can read
    and upload documents, so a login is strongly recommended."""
    if share and not auth:
        print("⚠️ Public link without a login: anyone with the URL can read your documents. "
              "Set a login (CLI: --auth user:password or RAG_AUTH; notebook: NB['UI_AUTH']).")
    demo = build_ui(rag, where)
    demo.queue(default_concurrency_limit=1).launch(share=share, debug=False, show_error=True, auth=auth)
    return demo
