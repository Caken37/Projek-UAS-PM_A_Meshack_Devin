# -*- coding: utf-8 -*-
"""Chatbot RAG: Asisten UU Pelindungan Data Pribadi (UU 27/2022) & UU ITE Perubahan Kedua (UU 1/2024).
Memuat index FAISS + chunks hasil notebook (folder rag_index/), lalu retrieve-then-generate dengan Gemini."""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import streamlit as st

st.set_page_config(page_title="Asisten UU PDP & UU ITE", page_icon="⚖️", layout="wide")

APP_DIR = Path(__file__).resolve().parent
INDEX_DIR = APP_DIR / "rag_index"
GEMINI_MODEL = "gemini-3.5-flash-lite"      # samakan dengan notebook
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
NOT_FOUND = "Informasi tersebut tidak ditemukan dalam dokumen yang tersedia."
PASAL_RE = re.compile(r"[Pp]asal\s+(\d+[A-Za-z]?)")

SYSTEM_PROMPT = (
    "Kamu adalah asisten tanya-jawab berbasis dokumen untuk UU No. 27 Tahun 2022 (Pelindungan Data Pribadi) "
    "dan UU No. 1 Tahun 2024 (Perubahan Kedua UU ITE). Aturan:\n"
    "1. Jawab dalam Bahasa Indonesia, HANYA berdasarkan KONTEKS yang diberikan. Jangan menambah pengetahuan di luar konteks.\n"
    "2. Kutip sumber dengan format [S1], [S2] sesuai nomor konteks, dan sebutkan nomor pasalnya.\n"
    "3. Jika konteks tidak memuat jawabannya, jawab persis: 'Informasi tersebut tidak ditemukan dalam dokumen yang tersedia.' Jangan menebak.\n"
    "4. Jika pertanyaan ambigu (misalnya tidak jelas undang-undang atau pasal mana yang dimaksud), jelaskan kemungkinan "
    "interpretasinya berdasarkan konteks atau ajukan satu pertanyaan klarifikasi.\n"
    "5. Jawaban ringkas dan jelas. Ini bukan nasihat hukum."
)

EXAMPLES = [
    "Berapa lama batas waktu pemberitahuan jika terjadi kegagalan pelindungan data pribadi?",
    "Apa hak subjek data pribadi untuk menghapus data dirinya?",
    "Apa ancaman pidana bagi penyebar berita bohong yang merugikan konsumen?",
    "Apa saja aturan tentang anak di UU PDP dan UU ITE?",
    "Apa sanksinya?",                                   # ambigu
    "Bagaimana cara mengurus paspor baru?",             # di luar cakupan
]


# ---------------------------------------------------------------- sumber daya (dimuat sekali)
@st.cache_resource(show_spinner="Memuat index dan model embedding (pertama kali bisa beberapa menit)...")
def load_resources():
    import faiss
    from sentence_transformers import SentenceTransformer
    with open(INDEX_DIR / "chunks.json", encoding="utf-8") as f:
        meta = json.load(f)
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    if index.ntotal != len(meta["chunks"]):
        raise RuntimeError("Jumlah vektor FAISS tidak sama dengan jumlah chunk — jalankan ulang notebook.")
    model = SentenceTransformer(meta["embed_model"])
    return meta, index, model


def get_api_key():
    try:
        key = st.secrets["GEMINI_API_KEY"]
        if key: return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY") or st.session_state.get("manual_key", "")


@st.cache_resource
def get_client(api_key):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=GEMINI_BASE, timeout=60, max_retries=0)


def ask_llm(system, user, api_key, max_tokens=1024, temperature=0.1):
    import openai
    client = get_client(api_key)
    for attempt in range(2):
        try:
            r = client.chat.completions.create(
                model=GEMINI_MODEL, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return (r.choices[0].message.content or "").strip()
        except openai.RateLimitError:
            if attempt == 1: raise
            time.sleep(15)
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError):
            if attempt == 1: raise
            time.sleep(2)


# ---------------------------------------------------------------- RAG (sama dengan notebook)
def retrieve(query, k, meta, index, model):
    chunks = meta["chunks"]
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q, index.ntotal)
    cited = {m.upper() for m in PASAL_RE.findall(query)}
    rows = []
    for s, i in zip(scores[0], idxs[0]):
        c = chunks[int(i)]
        bonus = 0.15 if cited and cited & {r.upper() for r in c["pasal_refs"]} else 0.0
        rows.append((float(s) + bonus, float(s), int(i)))
    rows.sort(reverse=True)
    out = []
    for final, raw, i in rows[:k]:
        item = dict(chunks[i]); item["similarity_score"] = round(raw, 4)
        out.append(item)
    return out


def build_search_query(question, history):
    if history and len(question.split()) <= 7:
        prev = [h["content"] for h in history if h["role"] == "user"]
        if prev: return prev[-1] + " " + question
    return question


def build_context(ctx, max_chars=6500):
    parts, used = [], 0
    for n, c in enumerate(ctx, 1):
        block = f"[S{n}] {c['doc_title']} | {c['section']} | {c['pasal']} | hal. PDF {c['pdf_page']}\n{c['text']}"
        if used + len(block) > max_chars: break
        parts.append(block); used += len(block)
    return "\n\n---\n\n".join(parts)


def build_user_prompt(question, ctx, history):
    hist = ""
    if history:
        hist = "RIWAYAT PERCAKAPAN:\n" + "\n".join(f"{h['role']}: {h['content']}" for h in history[-4:]) + "\n\n"
    return f"{hist}KONTEKS:\n{build_context(ctx)}\n\nPERTANYAAN: {question}\n\nJAWABAN:"


def answer_question(question, history, k, min_score, api_key, resources):
    meta, index, model = resources
    ctx = retrieve(build_search_query(question, history), k, meta, index, model)
    top = ctx[0]["similarity_score"] if ctx else 0.0
    if top < min_score:
        return {"content": NOT_FOUND, "ctx": [], "top": top, "mode": "ditolak_ambang"}
    answer = ask_llm(SYSTEM_PROMPT, build_user_prompt(question, ctx, history), api_key)
    return {"content": answer, "ctx": ctx, "top": top, "mode": "llm"}


# ---------------------------------------------------------------- tampilan
def render_sources(ctx, top):
    with st.expander(f"📚 Sumber dokumen yang digunakan ({len(ctx)} potongan, kemiripan tertinggi {top:.2f})"):
        for n, c in enumerate(ctx, 1):
            st.markdown(f"**[S{n}] {c['doc_title']}** — {c['section']} — {c['pasal']} · hal. PDF {c['pdf_page']} · kemiripan {c['similarity_score']:.2f}")
            st.caption(c["text"][:450] + ("…" if len(c["text"]) > 450 else ""))


def render_message(m):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("ctx"): render_sources(m["ctx"], m.get("top", 0.0))
            elif m.get("mode") == "ditolak_ambang":
                st.caption(f"Tidak ada potongan dokumen yang cukup relevan (kemiripan tertinggi {m.get('top', 0.0):.2f}).")


# ---------------------------------------------------------------- aplikasi
st.title("⚖️ Asisten UU Pelindungan Data Pribadi & UU ITE")
st.caption("Chatbot RAG: menjawab hanya dari UU No. 27 Tahun 2022 (PDP) dan UU No. 1 Tahun 2024 (Perubahan Kedua UU ITE). "
           "Bukan nasihat hukum.")

if not (INDEX_DIR / "faiss.index").exists() or not (INDEX_DIR / "chunks.json").exists():
    st.error("Folder rag_index/ (faiss.index + chunks.json) tidak ditemukan. Jalankan notebook sampai bagian 3 dan unggah hasilnya ke repo.")
    st.stop()

resources = load_resources()
meta = resources[0]

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Pengaturan")
    k = st.slider("Jumlah potongan dokumen (top-k)", 3, 8, 5)
    min_score = st.slider("Ambang kemiripan minimum", 0.0, 0.6, 0.25, 0.01,
                          help="Jika kemiripan tertinggi di bawah ambang ini, sistem menjawab 'tidak ditemukan' tanpa memanggil LLM.")
    if not get_api_key():
        st.text_input("Gemini API key", type="password", key="manual_key",
                      help="Atau isi lewat Secrets (GEMINI_API_KEY) di Streamlit Cloud.")
    if st.button("🗑️ Hapus riwayat percakapan"):
        st.session_state.messages = []
        st.rerun()
    st.subheader("Contoh pertanyaan")
    for ex in EXAMPLES:
        st.button(ex, key="ex_" + ex[:30], on_click=lambda t=ex: st.session_state.update(pending_question=t))
    st.subheader("Dokumen sumber")
    for v in meta.get("sources", {}).values():
        st.markdown(f"- [{v['judul']}]({v['url']})")

for m in st.session_state.messages:
    render_message(m)

typed = st.chat_input("Tulis pertanyaan tentang UU PDP atau UU ITE...")
question = typed or st.session_state.pop("pending_question", None)

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    render_message(st.session_state.messages[-1])
    api_key = get_api_key()
    with st.chat_message("assistant"):
        if not api_key:
            msg = {"role": "assistant", "content": "API key Gemini belum diisi. Isi di sidebar atau di Secrets Streamlit.", "ctx": [], "mode": "error"}
        else:
            try:
                with st.spinner("Mencari pasal yang relevan dan menyusun jawaban..."):
                    res = answer_question(question, history, k, min_score, api_key, resources)
                msg = {"role": "assistant", "content": res["content"], "ctx": res["ctx"], "top": res["top"], "mode": res["mode"]}
            except Exception as e:
                name = type(e).__name__
                hint = "Kuota API per menit habis, coba lagi sebentar lagi." if "RateLimit" in name else f"Terjadi kesalahan saat memanggil LLM ({name})."
                msg = {"role": "assistant", "content": hint, "ctx": [], "mode": "error"}
        st.markdown(msg["content"])
        if msg.get("ctx"): render_sources(msg["ctx"], msg.get("top", 0.0))
        elif msg.get("mode") == "ditolak_ambang":
            st.caption(f"Tidak ada potongan dokumen yang cukup relevan (kemiripan tertinggi {msg.get('top', 0.0):.2f}).")
    st.session_state.messages.append(msg)
