# Projek UAS PM — Asisten UU Pelindungan Data Pribadi & UU ITE (RAG Chatbot)

**Kelas:** [ A] · **Kelompok:** [Meshack_Devin] · **Anggota:** [Meshack A. A. Runtunuwu/240713099]/[Devin Oktarian/240712795]
**Demo (Streamlit Cloud):** (https://uas-deeplearning-a-meshack-devin.streamlit.app/)

Chatbot tanya-jawab berbasis **RAG (Retrieval-Augmented Generation)** yang menjawab pertanyaan hanya dari dua undang-undang,
dengan menampilkan pasal/dokumen sumber di setiap jawaban. *Bukan nasihat hukum.*

## Korpus dokumen
| Kode | Dokumen | Sumber | Catatan |
|---|---|---|---|
| UU_PDP_27_2022 | UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (batang tubuh + Penjelasan) | Anotasi Putusan MK 2025: https://s.mkri.id/public/content/infoumum/undang/pdf/Anotasi_151_UU%20No.%2027%20thn%202022%20PDP%20-hype.pdf | Memuat catatan Putusan MK 151/PUU-XXII/2024 (Pasal 53 ayat (1) huruf b) |
| UU_ITE_1_2024 | UU No. 1 Tahun 2024 tentang Perubahan Kedua atas UU No. 11 Tahun 2008 tentang ITE | https://peraturan.bpk.go.id/Details/274494/uu-no-1-tahun-2024 | Undang-undang *perubahan*: hanya memuat pasal yang diubah/ditambah; PDF scan dengan OCR yang dibersihkan |

Berkas PDF sumber **tidak disertakan** di repo (unduh dari tautan di atas). Repo memuat teks hasil pemrosesan di `rag_index/chunks.json`.
Diakses: Desember 2026.

## Arsitektur
1. **Preprocessing** — ekstraksi teks (pypdf), pembersihan header/OCR, pemisahan batang tubuh vs Penjelasan.
2. **Chunking** — per pasal (pasal panjang dipecah 160 kata, overlap 40 kata) + metadata: dokumen, bagian, pasal, BAB, halaman.
3. **Embedding & vector store** — `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi) + FAISS `IndexFlatIP` (cosine).
4. **Retrieve-then-generate** — top-k chunk (bonus skor bila pertanyaan menyebut nomor pasal) + ambang kemiripan minimum → prompt berkonteks → Gemini (`gemini-3.5-flash-lite`).
5. **Chat app (Streamlit)** — riwayat multi-turn, sumber dokumen ditampilkan, penolakan untuk pertanyaan di luar cakupan.

## Struktur repo
```
Notebook_RAG_CHAT_A_Meshack_Devin.ipynb   # pipeline lengkap + evaluasi
MainStreamlit_A_Meshack_Devin.py          # aplikasi chatbot
requirements.txt
rag_index/        faiss.index, chunks.json     # hasil notebook (dipakai aplikasi)
outputs/          test_predictions_rag.json    # prediksi test set + metrik per pertanyaan
```

## Menjalankan lokal
```bash
pip install -r requirements.txt
export GEMINI_API_KEY    
streamlit run MainStreamlit_Kelas_NamaKEL.py
```

## Deploy di Streamlit Cloud
1. Push repo ke GitHub (publik). 2. share.streamlit.io → *New app* → pilih repo & branch → *Main file path*: `MainStreamlit_A_Meshack_Devin.py`.
3. *Advanced settings → Secrets*: `GEMINI_API_KEY = "Gemini APi key"`. 4. Deploy (muat pertama lambat karena model embedding diunduh).

## Evaluasi (isi dari output notebook bagian 6)
| Metrik | Nilai |
|---|---|
| Jumlah pertanyaan test set | 21 (18 dalam cakupan, 1 ambigu, 2 di luar cakupan) |
| Rata-rata Recall@5 | 0.861 |
| Rata-rata Precision@5 | 0.322 |
| Grounding kata / angka (leksikal) |  0.737 / 0.593|
| Juri LLM: faithfulness / correctness (0–5) | [4.722] / [3.556] |
| Perilaku pertanyaan ambigu & di luar cakupan | [1] |

## Keterbatasan
- Hanya dua dokumen; peraturan turunan (PP, putusan MK lain) tidak tercakup.
- UU ITE 1/2024 adalah undang-undang perubahan, bukan teks lengkap UU ITE.
- Teks UU ITE berasal dari PDF scan; label pasal diperbaiki otomatis, kesalahan OCR kecil pada ayat masih mungkin.
- Skor juri LLM dan grounding leksikal adalah pendekatan, bukan kebenaran mutlak. Sistem bukan pengganti nasihat hukum.
