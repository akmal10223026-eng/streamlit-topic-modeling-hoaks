"""Aplikasi Topic Modeling Hoaks Komdigi.

Adaptasi referensi tampilan bertahap NLP (satu halaman panjang,
Tahap 1-2-3-5-4) untuk tugas kelompok: dataset hoaks Komdigi Anggota 1
dan model LDA/NMF K=7 Anggota 2 Revisi. Lima model lain di referensi
(sentimen, spam, translasi, summarization, chatbot) tidak diimplementasikan
penuh karena dataset tugas ini tanpa label/pasangan teks; fokus Tahap 5
adalah Topic Modeling, sesuai model kelompok.
"""

import io
import json
import math
import re
import string
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "dataset_preprocessing_hoaks_komdigi_2026.csv"
PYLDAVIS_PATH = MODEL_DIR / "pyldavis_lda_k7.html"

LDA_TOPICS = {
    0: [("sosial", .148), ("medium", .081), ("video", .078), ("facebook", .062), ("beredar", .022), ("counter", .017), ("youtube", .012), ("tersebut", .012), ("kanal", .011), ("pada", .011)],
    1: [("sosial", .079), ("medium", .050), ("program", .048), ("video", .031), ("bahwa", .013), ("menjadi", .013), ("beredar", .012), ("search", .012), ("image", .012), ("pengecekan", .012)],
    2: [("triliun", .014), ("mada", .010), ("alumnus", .010), ("simpson", .010), ("suparman", .010), ("halal", .010), ("satu", .010), ("universitas", .005), ("platform", .005), ("monetary", .005)],
    3: [("sosial", .089), ("video", .073), ("medium", .055), ("intelligence", .047), ("facebook", .036), ("moderation", .032), ("artificial", .030), ("hive", .026), ("counter", .022), ("foto", .022)],
    4: [("sosial", .123), ("turnbackhoaxid", .057), ("tiktok", .048), ("counter", .047), ("medium", .039), ("video", .030), ("tautan", .018), ("formulir", .017), ("tersebut", .017), ("informasi", .016)],
    5: [("email", .033), ("formulir", .031), ("seperti", .029), ("turnbackhoaxid", .025), ("digital", .022), ("meminta", .022), ("sosial", .021), ("datum", .021), ("pribadi", .018), ("tiktok", .015)],
    6: [("akun", .166), ("sosial", .091), ("beredar", .072), ("medium", .066), ("counter", .024), ("tiktok", .022), ("link", .017), ("cpns", .016), ("untuk", .014), ("hoak", .014)],
}
NMF_TOPICS = {
    0: [("facebook", 1.904), ("sosial", 1.893), ("medium", 1.679), ("beredar", 1.101), ("foto", .451), ("artikel", .433), ("informasi", .271), ("pada", .182), ("sebuah", .154), ("untuk", .122)],
    1: [("video", 2.184), ("medium", .490), ("tersebut", .267), ("youtube", .255), ("kanal", .184), ("kontek", .175), ("pada", .166), ("sosial", .152), ("dengan", .105), ("tiktok", .092)],
    2: [("akun", 2.054), ("beredar", .492), ("medium", .153), ("profil", .151), ("dina", .145), ("untuk", .137), ("sebuah", .135), ("tersebut", .112), ("tiktok", .098), ("pribadi", .095)],
    3: [("turnbackhoaxid", 1.493), ("tiktok", 1.143), ("sosial", .601), ("formulir", .302), ("pribadi", .195), ("tautan", .142), ("dalam", .109), ("email", .090), ("rekrutman", .082), ("medium", .067)],
    4: [("intelligence", 1.010), ("moderation", .970), ("hive", .866), ("artificial", .776), ("menggunakan", .605), ("dengan", .505), ("foto", .488), ("probabilita", .432), ("pendeteksi", .318), ("dihasilkan", .288)],
    5: [("counter", 1.711), ("link", .698), ("sosial", .488), ("menjadi", .093), ("dalam", .079), ("hoak", .079), ("pada", .071), ("mendaftar", .064), ("sebagai", .063), ("untuk", .058)],
    6: [("program", 1.760), ("mendaftar", .235), ("link", .128), ("kompascom", .126), ("mengakse", .125), ("pendaftaran", .103), ("tautan", .095), ("penelusuran", .094), ("suara", .093), ("kementerian", .090)],
}
LEMMA_MAP = {"media": "medium", "konteks": "kontek", "data": "datum", "hoaks": "hoak"}
STOPWORDS_ID = set("yang dan di ke dari ini itu dengan untuk pada adalah ada akan atau juga sudah saya anda kami kita mereka dia ia tersebut dalam sebagai oleh karena saat telah dapat lebih sangat hanya namun tetapi jika maka agar supaya ketika setelah sebelum antara tentang seperti menjadi menggunakan dilakukan berdasarkan melalui terhadap kepada bagi para setiap lain sebuah suatu orang tahun hari penjelasan".split())
STOPWORDS_EN = set("the a an and or of to in is are was were be been being for on with as by at from this that it its into about over after before between through during each other more most such no nor not only own same so than too very can will just should now".split())


@st.cache_data(show_spinner=False)
def load_example_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig")


@st.cache_resource(show_spinner="Memuat model pretrained LDA & NMF...")
def load_pretrained_models():
    import joblib
    from gensim import corpora
    from gensim.models import LdaModel
    dictionary = corpora.Dictionary.load(str(MODEL_DIR / "dictionary_hoaks.dict"))
    lda = LdaModel.load(str(MODEL_DIR / "lda_hoaks_k7.model"))
    nmf = joblib.load(MODEL_DIR / "nmf_hoaks_k7.joblib")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer_hoaks.joblib")
    return dictionary, lda, nmf, vectorizer


def parse_slang(text: str) -> dict:
    result = {}
    for pair in text.split(","):
        if ":" in pair:
            key, value = pair.split(":", 1)
            if key.strip():
                result[key.strip().lower()] = value.strip().lower()
    return result


@st.cache_resource(show_spinner=False)
def get_stemmer():
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        return StemmerFactory().create_stemmer()
    except Exception:
        return None


@lru_cache(maxsize=None)
def stem_token(token: str) -> str:
    """Stem satu token unik saja; token berulang memakai hasil cache.

    Tanpa cache ini, stemming Sastrawi atas 1.535 dokumen membuat render
    pertama aplikasi sangat lama karena kata yang sama di-stem berulang kali.
    """
    stemmer = get_stemmer()
    return stemmer.stem(token) if stemmer is not None else token


def preprocessing_steps(text: str, cfg: dict) -> list[tuple[str, str]]:
    """Kembalikan tahapan preprocessing seperti tabel referensi."""
    steps = [("0. Teks Asli (Raw)", str(text))]
    current = str(text)
    if cfg["clean_url"]:
        current = re.sub(r"http\S+|www\.\S+|@\w+|#\w+", " ", current)
    steps.append(("1. Cleansing (URL/Mention/Hashtag)", current.strip()))
    if cfg["clean_number"]:
        current = re.sub(r"\d+", " ", current)
    steps.append(("2. Hapus Angka", re.sub(r"\s+", " ", current).strip()))
    if cfg["clean_punct"]:
        current = re.sub(r"[^\w\s]", " ", current, flags=re.UNICODE)
        current = re.sub(r"[^\x00-\x7F]+", " ", current)
    steps.append(("3. Hapus Tanda Baca & Emoji", re.sub(r"\s+", " ", current).strip()))
    if cfg["case_folding"]:
        current = current.lower()
    steps.append(("4. Case Folding (Lowercase)", re.sub(r"\s+", " ", current).strip()))
    tokens = current.split()
    if cfg["use_slang"]:
        slang = parse_slang(cfg["slang_text"])
        tokens = [slang.get(t.lower(), t) for t in tokens]
    steps.append(("5. Normalisasi Slang", " ".join(tokens)))
    tokens = [t for t in tokens if len(t) >= 3]
    steps.append(("6. Tokenisasi", ", ".join(tokens)))
    if cfg["remove_stopwords"]:
        stops = STOPWORDS_ID if cfg["language"] == "Bahasa Indonesia" else STOPWORDS_EN
        extra = {s.strip().lower() for s in cfg["extra_stopwords"].split(",") if s.strip()}
        tokens = [t for t in tokens if t.lower() not in stops | extra]
    steps.append(("7. Stopword Removal", " ".join(tokens)))
    if cfg["stemming"] and cfg["language"] == "Bahasa Indonesia":
        tokens = [stem_token(t) for t in tokens]
    steps.append(("8. Stemming / Lemmatization (Hasil Akhir)", " ".join(tokens)))
    return steps


def final_tokens(text: str, cfg: dict) -> list[str]:
    return preprocessing_steps(text, cfg)[-1][1].split()


@st.cache_data(show_spinner=False)
def process_all_texts(texts: tuple, cfg_items: tuple) -> list[list[str]]:
    """Preprocessing seluruh dataset, di-cache agar rerun Streamlit cepat."""
    cfg = dict(cfg_items)
    return [final_tokens(t, cfg) for t in texts]


def topic_frame(topics: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"Topik": i + 1, "Kata kunci teratas": ", ".join(w for w, _ in words)}
        for i, words in topics.items()
    ])


def read_uploaded_dataset(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith(".txt"):
        lines = uploaded.getvalue().decode("utf-8", errors="ignore").splitlines()
        return pd.DataFrame({"teks": [line for line in lines if line.strip()]})
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    return pd.read_csv(uploaded, encoding="utf-8-sig")


def stage1(language: str):
    st.header("Tahap 1: Pembacaan Dataset & Konfigurasi Kolom")
    source = st.radio(
        "Pilih Sumber Data Simulasi:",
        ["Gunakan Dataset Contoh", "Unggah Dataset Sendiri (.txt, .csv, .xlsx)"],
        horizontal=True,
    )
    st.info("Jenis dataset contoh: **Topic Modeling (Kumpulan Dokumen Tanpa Label)** — artikel klarifikasi hoaks Komdigi dari Anggota 1.")
    example_df = load_example_dataset()
    with st.expander("📥 Unduh File Dataset Contoh (.txt / .csv / .xlsx)"):
        col1, col2, col3 = st.columns(3)
        col1.download_button(
            "📄 Unduh dataset_contoh.txt",
            data="\n".join(example_df["teks"].astype(str)).encode("utf-8"),
            file_name="dataset_contoh.txt", mime="text/plain")
        col2.download_button(
            "📊 Unduh dataset_contoh.csv", data=DATA_PATH.read_bytes(),
            file_name="dataset_contoh.csv", mime="text/csv")
        buffer = io.BytesIO()
        try:
            example_df.head(100).to_excel(buffer, index=False)
            col3.download_button(
                "📗 Unduh dataset_contoh.xlsx", data=buffer.getvalue(),
                file_name="dataset_contoh.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            col3.caption("Export xlsx butuh openpyxl.")
    if source == "Gunakan Dataset Contoh":
        df = example_df
    else:
        uploaded = st.file_uploader(
            "Unggah file dataset Anda di sini:", type=["txt", "csv", "xlsx", "xls"])
        if uploaded is None:
            st.warning("⚠️ Silakan unggah file dataset (.txt, .csv, atau .xlsx) pada kotak di atas untuk memulai simulasi.")
            return None
        try:
            df = read_uploaded_dataset(uploaded)
        except Exception as exc:
            st.error(f"Dataset gagal dibaca: {exc}")
            return None
    if df.empty:
        st.error("Dataset kosong.")
        return None
    st.subheader("🎯 Konfigurasi Kolom Dataset")
    columns = list(df.columns)
    text_default = columns.index("teks") if "teks" in columns else 0
    col1, col2, col3 = st.columns(3)
    text_column = col1.selectbox("1. Pilih Kolom Teks Utama (Wajib):", columns, index=text_default)
    label_column = col2.selectbox(
        "2. Pilih Kolom Label/Target (Opsional):",
        ["(Tidak Ada)"] + columns,
        index=(columns.index("label") + 1) if "label" in columns else 0)
    pair_column = col3.selectbox(
        "3. Pilih Kolom Pasangan Teks (Opsional):",
        ["(Tidak Ada / Gunakan Simulasi Otomatis)"] + columns)
    tab_preview, tab_analysis, tab_tutorial = st.tabs([
        "📊 Pratinjau Dataset Aktif",
        "🧭 Analisis Kesesuaian Model NLP dengan Dataset Ini",
        "💻 Tutorial Kode Pembacaan Data di Google Colab",
    ])
    with tab_preview:
        sim_rows = st.slider(
            "Jumlah baris dokumen yang disimulasikan di layar (agar matriks dan model cepat dieksekusi):",
            min_value=2, max_value=len(df), value=min(20, len(df)))
        preview = df.head(sim_rows).copy()
        preview.insert(0, "Kode_Doc", [f"D{i + 1}" for i in range(len(preview))])
        st.dataframe(preview, use_container_width=True, hide_index=True)
    with tab_analysis:
        st.markdown("### Analisis Karakteristik & Rekomendasi Model untuk Dataset Aktif")
        st.write(f"Total Dokumen: {len(df)} baris. Kolom Terdeteksi: {', '.join(columns)}.")
        rows = [
            ("Topic Modeling LDA", "✅", "Kumpulan dokumen tanpa label, sesuai model kelompok."),
            ("Topic Modeling NMF (TF-IDF)", "✅", "Kumpulan dokumen tanpa label, sesuai model kelompok."),
            ("Jumlah dokumen", str(len(df)), "Dokumen aktif yang akan diproses pada tahap berikutnya."),
            ("Kolom teks utama", text_column, "Kolom yang dipakai untuk preprocessing dan pemodelan topik."),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Pemeriksaan", "Status/Nilai", "Keterangan"]),
                     use_container_width=True, hide_index=True)
        st.caption("Tugas kelompok ini hanya Topic Modeling, jadi aplikasi tidak menampilkan model sentimen, spam, translasi, summarization, atau chatbot.")
    with tab_tutorial:
        st.markdown("### Kode Implementasi Pembacaan Data di Google Colab")
        st.code(
            "import pandas as pd\n\n"
            "df = pd.read_csv('dataset_preprocessing_hoaks_komdigi_2026.csv', encoding='utf-8-sig')\n"
            f"df = df.rename(columns={{{text_column!r}: 'teks_utama'}})\n"
            "df.insert(0, 'Kode_Doc', [f'D{i+1}' for i in range(len(df))])\n"
            "df.head()", language="python")
    return {
        "df": df, "text_column": text_column,
        "label_column": None if label_column == "(Tidak Ada)" else label_column,
        "pair_column": None if pair_column.startswith("(Tidak Ada") else pair_column,
        "sim_rows": sim_rows, "language": language,
    }


def stage2(data: dict) -> dict:
    st.header("Tahap 2: Text Preprocessing")
    language = data["language"]
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1. Cleansing & Case Folding**")
        clean_url = st.checkbox("Hapus URL, @Mention, #Hashtag", value=True)
        clean_number = st.checkbox("Hapus Angka", value=True)
        clean_punct = st.checkbox("Hapus Tanda Baca & Emoji", value=True)
        case_folding = st.checkbox("Case Folding (Lowercase)", value=True)
    with col2:
        st.markdown("**2. Normalisasi Kata Tidak Baku**")
        use_slang = st.checkbox("Aktifkan Kamus Normalisasi Slang", value=True)
        default_slang = (
            "bangettt: sangat, bgt: sangat, mantap: enak, nunggu: menunggu, "
            "gak: tidak, nggak: tidak, yg: yang, dgn: dengan, utk: untuk, krn: karena"
            if language == "Bahasa Indonesia" else
            "itttt: it, mins: minutes, u: you, r: are")
        slang_text = st.text_area("Kamus Slang (`kata_slang: kata_baku`):", value=default_slang)
    with col3:
        st.markdown("**3. Stopword Removal & Stemming**")
        remove_stopwords = st.checkbox("Hapus Stopwords", value=True)
        default_extra = "wah, sangat, sekali, banget" if language == "Bahasa Indonesia" else "wow, really, quite, very, too, absolutely"
        extra_stopwords = st.text_input("Tambahan Stopwords (pisahkan koma):", value=default_extra)
        stemming = st.checkbox("Aktifkan Stemming / Lemmatization", value=True)
    cfg = {
        "language": language, "clean_url": clean_url,
        "clean_number": clean_number, "clean_punct": clean_punct,
        "case_folding": case_folding, "use_slang": use_slang,
        "slang_text": slang_text, "remove_stopwords": remove_stopwords,
        "extra_stopwords": extra_stopwords, "stemming": stemming,
    }
    df = data["df"]
    texts = df[data["text_column"]].fillna("").astype(str).tolist()
    sim_texts = texts[:data["sim_rows"]]
    with st.spinner("Menjalankan preprocessing..."):
        all_token_lists = process_all_texts(
            tuple(texts), tuple(sorted(cfg.items())))
    sim_token_lists = all_token_lists[:data["sim_rows"]]
    tab_steps, tab_before_after, tab_tutorial = st.tabs([
        "🔬 Simulasi Tabel Tahapan (Per Kalimat)",
        "📋 Simulasi Seluruh Dokumen (Before vs After)",
        "💻 Tutorial Kode Preprocessing di Google Colab",
    ])
    with tab_steps:
        options = [f"D{i + 1}: '{t[:90]}'" for i, t in enumerate(sim_texts)]
        chosen = st.selectbox("Pilih Dokumen untuk Dibedah Tahap demi Tahap:", options)
        idx = options.index(chosen)
        steps = preprocessing_steps(sim_texts[idx], cfg)
        st.dataframe(pd.DataFrame(steps, columns=["Tahap Preprocessing", "Hasil Teks"]),
                     use_container_width=True, hide_index=True)
        st.write("Token akhir:", " · ".join(sim_token_lists[idx]))
        st.write("**Hasil Akhir Preprocessing (Clean Text):**", " ".join(sim_token_lists[idx]))
    with tab_before_after:
        st.dataframe(pd.DataFrame({
            "Kode_Doc": [f"D{i + 1}" for i in range(len(sim_texts))],
            "Teks Asli": sim_texts,
            "Hasil Akhir Preprocessing": [" ".join(t) for t in sim_token_lists],
        }), use_container_width=True, hide_index=True)
    with tab_tutorial:
        st.markdown("### Kode Implementasi Preprocessing di Google Colab")
        st.code(
            "import re\nfrom Sastrawi.Stemmer.StemmerFactory import StemmerFactory\n"
            "from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory\n\n"
            "stemmer = StemmerFactory().create_stemmer()\n"
            "stopword = StopWordRemoverFactory().create_stop_word_remover()\n\n"
            "def preprocessing(teks):\n"
            "    teks = re.sub(r'http\\S+|@\\w+|#\\w+', ' ', str(teks).lower())\n"
            "    teks = re.sub(r'[^a-z\\s]', ' ', teks)\n"
            "    teks = stopword.remove(teks)\n"
            "    return stemmer.stem(teks)", language="python")
    data.update({"cfg": cfg, "token_lists": all_token_lists,
                 "sim_token_lists": sim_token_lists})
    return data


def stage3(data: dict) -> None:
    st.header("Tahap 3: Representasi Numerik (Count / BoW & TF-IDF)")
    formula = st.radio(
        "Pilih Versi Rumus Perhitungan TF-IDF:",
        ["1. Rumus Teori Dasar (Hitungan Manual Buku)",
         "2. Rumus Standar Scikit-Learn (Python Default)"])
    theory = formula.startswith("1.")
    if theory:
        col1, col2 = st.columns(2)
        tf_variation = col1.selectbox(
            "Variasi TF (Term Frequency):",
            ["Raw Count (Jumlah Kemunculan Mentah)",
             "Normalized TF (Frekuensi / Total Kata di Dokumen)"])
        use_l2 = col2.checkbox("Aktifkan Normalisasi Vektor L2 (Euclidean Norm)", value=True)
    else:
        tf_variation = "Raw Count (Jumlah Kemunculan Mentah)"
        use_l2 = True
        st.info("Pada Scikit-Learn: TF menggunakan Raw Count, IDF menggunakan rumus ln((1+N)/(1+DF)) + 1, diikuti L2 Normalization.")
    token_lists = data["sim_token_lists"]
    vocab = sorted({token for tokens in token_lists for token in tokens})
    if not vocab:
        st.warning("Tidak ada token hasil preprocessing untuk dibuatkan matriks.")
        return
    # Batasi kolom tampilan agar matriks tetap terbaca; hitungan memakai kosakata ini.
    df_counts = Counter(token for tokens in token_lists for token in set(tokens))
    display_vocab = sorted(vocab, key=lambda t: (-df_counts[t], t))[:60]
    display_vocab = sorted(display_vocab)
    bow = np.array([[tokens.count(term) for term in display_vocab]
                    for tokens in token_lists], dtype=float)
    if tf_variation.startswith("Normalized"):
        lengths = np.maximum(bow.sum(axis=1, keepdims=True), 1)
        tf = bow / lengths
    else:
        tf = bow.copy()
    n_docs = len(token_lists)
    doc_freq = np.array([df_counts[term] for term in display_vocab], dtype=float)
    if theory:
        idf = np.log10(n_docs / np.maximum(doc_freq, 1))
    else:
        idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1
    tfidf = tf * idf
    if use_l2:
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        tfidf_display = tfidf / np.maximum(norms, 1e-12)
    else:
        norms = np.ones((n_docs, 1))
        tfidf_display = tfidf
    index = [f"D{i + 1}" for i in range(n_docs)]
    tabs = st.tabs(["Matriks Count / BoW", "Matriks TF", "Tabel DF & IDF",
                    "Matriks TF-IDF & Bedah Hitungan",
                    "Tutorial Kode BoW & TF-IDF di Google Colab"])
    with tabs[0]:
        st.markdown("### Matriks Bag of Words (CountVectorizer)")
        st.dataframe(pd.DataFrame(bow.astype(int), index=index, columns=display_vocab),
                     use_container_width=True)
    with tabs[1]:
        st.dataframe(pd.DataFrame(tf, index=index, columns=display_vocab).round(4),
                     use_container_width=True)
    with tabs[2]:
        idf_label = "IDF = log10(N / DF)" if theory else "IDF = ln((1+N)/(1+DF)) + 1"
        st.dataframe(pd.DataFrame({
            "Term (Kata)": display_vocab,
            "DF (Jumlah Dokumen)": doc_freq.astype(int),
            idf_label: np.round(idf, 4),
        }), use_container_width=True, hide_index=True)
    with tabs[3]:
        st.markdown("### Matriks Akhir TF-IDF")
        st.dataframe(pd.DataFrame(tfidf_display, index=index, columns=display_vocab).round(4),
                     use_container_width=True)
        st.markdown("### Bedah Hitungan Manual per Kata")
        col1, col2 = st.columns(2)
        doc_options = [f"D{i + 1}: '{' '.join(t)[:70]}'" for i, t in enumerate(token_lists)]
        chosen_doc = col1.selectbox("Pilih Dokumen:", doc_options)
        chosen_term = col2.selectbox("Pilih Kata (Term):", display_vocab)
        d = doc_options.index(chosen_doc)
        j = display_vocab.index(chosen_term)
        st.markdown(
            f"- Kata **{chosen_term}** muncul **{int(bow[d, j])} kali** di D{d + 1} → TF = **{tf[d, j]:.4f}**\n"
            f"- DF = **{int(doc_freq[j])}** dari {n_docs} dokumen → IDF = **{idf[j]:.4f}**\n"
            f"- TF-IDF awal = TF × IDF = **{tfidf[d, j]:.4f}**"
            + (f"\n- TF-IDF L2Norm = {tfidf[d, j]:.4f} / {norms[d, 0]:.4f} = **{tfidf_display[d, j]:.4f}**" if use_l2 else "")
        )
    with tabs[4]:
        st.code(
            "from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer\n\n"
            "bow = CountVectorizer().fit_transform(texts)\n"
            "tfidf = TfidfVectorizer().fit_transform(texts)\n"
            "print(bow.shape, tfidf.shape)", language="python")
    st.caption("Matriks simulasi memakai dokumen pada slider Tahap 1 dan maksimal 60 fitur teratas agar terbaca; pelatihan Tahap 5 memakai seluruh dataset aktif.")


@st.cache_data(show_spinner="Melatih model topic modeling...")
def train_topic_model(texts: tuple, algorithm: str, num_topics: int, num_keywords: int):
    token_lists = [t.split() for t in texts if t.strip()]
    if algorithm.startswith("NMF"):
        from sklearn.decomposition import NMF
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_df=0.95, min_df=2, max_features=3000)
        matrix = vectorizer.fit_transform([" ".join(t) for t in token_lists])
        model = NMF(n_components=num_topics, init="nndsvda",
                    random_state=100, max_iter=400)
        weights = model.fit_transform(matrix)
        features = vectorizer.get_feature_names_out()
        topics = {
            i: [(features[j], float(w[j])) for j in w.argsort()[::-1][:num_keywords]]
            for i, w in enumerate(model.components_)
        }
        totals = weights.sum(axis=1, keepdims=True)
        distributions = (weights / np.maximum(totals, 1e-12)).tolist()
        return topics, distributions
    from gensim import corpora
    from gensim.models import LdaModel
    dictionary = corpora.Dictionary(token_lists)
    dictionary.filter_extremes(no_below=2, no_above=0.95)
    corpus = [dictionary.doc2bow(t) for t in token_lists]
    model = LdaModel(corpus=corpus, id2word=dictionary,
                     num_topics=num_topics, random_state=100, passes=10)
    topics = {i: model.show_topic(i, topn=num_keywords) for i in range(num_topics)}
    distributions = [
        [dict(model.get_document_topics(bow, minimum_probability=0.0)).get(i, 0.0)
         for i in range(num_topics)]
        for bow in corpus
    ]
    return topics, distributions


def topic_modeling_panel(data: dict) -> None:
    st.markdown("### 5. Topic Modeling (Berdasarkan Dataset Aktif)")
    col1, col2, col3 = st.columns(3)
    algorithm = col1.selectbox(
        "Pilih Algoritma:",
        ["LDA (Latent Dirichlet Allocation)", "NMF (Non-Negative Matrix Factorization)"])
    num_topics = col2.slider("Jumlah Topik (K):", min_value=2, max_value=15, value=7)
    num_keywords = col3.slider("Jumlah Kata Kunci per Topik:", min_value=3, max_value=10, value=5)
    texts = tuple(" ".join(t) for t in data["token_lists"] if t)
    try:
        topics, distributions = train_topic_model(
            texts, algorithm, int(num_topics), int(num_keywords))
    except Exception as exc:
        st.error(f"Pelatihan model gagal: {exc}")
        return
    st.caption(
        f"Model dilatih dari {len(texts)} dokumen dataset aktif hasil Tahap 2. "
        "Default K=7 mengikuti model kelompok Anggota 2 Revisi."
    )
    topic_items = list(topics.items())
    for start in range(0, len(topic_items), 2):
        cols = st.columns(2)
        for col, (topic_id, words) in zip(cols, topic_items[start:start + 2]):
            with col:
                st.markdown(f"#### Topik {topic_id + 1}")
                chart = pd.DataFrame(words, columns=["Kata", "Bobot"]).set_index("Kata")
                st.bar_chart(chart, horizontal=True)
    sim_count = min(data["sim_rows"], len(distributions))
    rows = []
    for i in range(sim_count):
        dist = distributions[i]
        rows.append({
            "Kode_Doc": f"D{i + 1}",
            "Teks_Dokumen": " ".join(data["token_lists"][i])[:220],
            "Topik_Dominan": f"Topik {int(np.argmax(dist)) + 1}",
            "Distribusi Probabilitas Topik": [round(float(x), 4) for x in dist],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    with st.expander("Model pretrained kelompok Anggota 2 Revisi, coherence, pyLDAvis, dan coba teks baru"):
        col1, col2 = st.columns(2)
        col1.metric("Coherence c_v LDA pretrained", "0,3756")
        col2.metric("Coherence c_v NMF pretrained", "0,4613")
        tab_lda, tab_nmf, tab_vis = st.tabs(["Topik LDA pretrained", "Topik NMF pretrained", "Visualisasi pyLDAvis"])
        with tab_lda:
            st.dataframe(topic_frame(LDA_TOPICS), use_container_width=True, hide_index=True)
        with tab_nmf:
            st.dataframe(topic_frame(NMF_TOPICS), use_container_width=True, hide_index=True)
        with tab_vis:
            if PYLDAVIS_PATH.exists():
                components.html(PYLDAVIS_PATH.read_text(encoding="utf-8", errors="ignore"),
                                height=800, scrolling=True)
        st.warning(
            "Artefak pretrained dilatih dari 703 dokumen terfilter dengan stopword "
            "Inggris + lemmatisasi spaCy Inggris, bukan langsung dari tokens_stemmed "
            "Anggota 1, sehingga kata platform mendominasi topik."
        )
        text = st.text_area(
            "Coba teks baru pada model pretrained", height=140,
            placeholder="Beredar unggahan video di media sosial Facebook yang mengklaim...")
        if st.button("Analisis dengan Model Pretrained", type="primary"):
            if not text.strip():
                st.warning("Isi teksnya dulu.")
            else:
                table = str.maketrans({char: "" for char in string.punctuation})
                tokens = [LEMMA_MAP.get(t, t) for t in text.translate(table).lower().split()
                          if not t.isdigit() and len(t) > 3]
                st.write("Token:", ", ".join(tokens) or "(kosong)")
                try:
                    dictionary, lda, nmf, vectorizer = load_pretrained_models()
                    bow = dictionary.doc2bow(tokens)
                    if sum(count for _, count in bow) < 3:
                        st.warning("Kata yang dikenal model sangat sedikit, hasil topik tidak dapat diandalkan.")
                    lda_dist = dict(lda.get_document_topics(bow, minimum_probability=0.0))
                    weights = nmf.transform(vectorizer.transform([" ".join(tokens)]))[0]
                    total = weights.sum()
                    result = pd.DataFrame({
                        "Topik": list(range(1, 8)),
                        "LDA": [lda_dist.get(i, 0.0) for i in range(7)],
                        "NMF": [float(w / total) if total > 0 else 0.0 for w in weights],
                    }).set_index("Topik")
                    st.bar_chart(result)
                    st.dataframe(result.style.format("{:.2%}"), use_container_width=True)
                    st.caption("Distribusi topik bukan deteksi hoaks dan bukan vonis benar/salah.")
                except Exception as exc:
                    st.error(f"Model pretrained gagal dimuat/dijalankan: {exc}")


def stage5(data: dict, enabled: bool) -> None:
    st.header("Tahap 5: Pemodelan Topik Sesuai Dataset Anda")
    if not enabled:
        st.info("Aktifkan Tahap 5 di sidebar untuk menjalankan pemodelan topik.")
        return
    st.write(
        "Model yang dijalankan pada dataset aktif adalah **Topic Modeling** "
        "dengan algoritma LDA atau NMF, mengikuti tugas kelompok dan model "
        "Anggota 2 Revisi."
    )
    topic_modeling_panel(data)

def build_notebook(language: str, text_column: str, num_topics: int,
                   mode: str, student_name: str) -> bytes:
    worksheet = mode.startswith("📝")
    todo = "\n# TODO mahasiswa: lengkapi bagian ini" if worksheet else ""
    cells = [
        ("markdown", f"# Topic Modeling Hoaks Komdigi\nNama Mahasiswa / Kelas: {student_name}\nMode: {mode}\nUpload dataset CSV ke Colab, sesuaikan nama file, lalu jalankan sel berurutan."),
        ("code", "!pip install -q gensim scikit-learn Sastrawi pyLDAvis"),
        ("code", "import re\nimport pandas as pd\n\nDATASET = 'dataset_preprocessing_hoaks_komdigi_2026.csv'\nKOLOM_TEKS = " + repr(text_column) + f"\nBAHASA = {language!r}\nJUMLAH_TOPIK = {num_topics}\n\ndf = pd.read_csv(DATASET, encoding='utf-8-sig')\nprint(df.shape)\ndf.head()"),
        ("markdown", "## Text Preprocessing"),
        ("code", "from Sastrawi.Stemmer.StemmerFactory import StemmerFactory\nfrom Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory\n\nstemmer = StemmerFactory().create_stemmer()\nstopword = StopWordRemoverFactory().create_stop_word_remover()\n\ndef preprocessing(teks):" + todo + "\n    teks = re.sub(r'http\\S+|@\\w+|#\\w+', ' ', str(teks).lower())\n    teks = re.sub(r'[^a-z\\s]', ' ', teks)\n    teks = stopword.remove(teks)\n    return stemmer.stem(teks)\n\ntexts = [preprocessing(t) for t in df[KOLOM_TEKS].fillna('')]\ntoken_lists = [t.split() for t in texts]\nprint(texts[:2])"),
        ("markdown", "## Representasi TF-IDF dan Model NMF"),
        ("code", "from sklearn.feature_extraction.text import TfidfVectorizer\nfrom sklearn.decomposition import NMF\n\nvectorizer = TfidfVectorizer(max_df=0.95, min_df=2, max_features=3000)\ntfidf = vectorizer.fit_transform(texts)\nnmf = NMF(n_components=JUMLAH_TOPIK, init='nndsvda', random_state=100, max_iter=400)" + todo + "\nW = nmf.fit_transform(tfidf)\nfeatures = vectorizer.get_feature_names_out()\nfor i, weights in enumerate(nmf.components_):\n    top = weights.argsort()[::-1][:10]\n    print(f'Topik NMF {i+1}:', ', '.join(features[j] for j in top))"),
        ("markdown", "## Model LDA dan Evaluasi Coherence"),
        ("code", "from gensim import corpora\nfrom gensim.models import LdaModel, CoherenceModel\n\ndictionary = corpora.Dictionary(token_lists)\ndictionary.filter_extremes(no_below=2, no_above=0.95)\ncorpus = [dictionary.doc2bow(t) for t in token_lists]\nlda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=JUMLAH_TOPIK, random_state=100, passes=10)" + todo + "\nfor i, topic in lda.print_topics(num_words=10):\n    print(f'Topik LDA {i+1}:', topic)\ncoherence = CoherenceModel(model=lda, texts=token_lists, dictionary=dictionary, coherence='c_v').get_coherence()\nprint('Coherence c_v LDA:', coherence)"),
    ]
    notebook = {
        "cells": [
            {"cell_type": kind, "metadata": {},
             **({"source": source.splitlines(keepends=True)} if kind == "markdown"
                else {"execution_count": None, "outputs": [],
                      "source": source.splitlines(keepends=True)})}
            for kind, source in cells
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=2).encode("utf-8")


def stage4(data: dict) -> None:
    st.header("Tahap 4: Export ke Jupyter Notebook (.ipynb) Sesuai Dataset & Model")
    st.write("File .ipynb yang dihasilkan berisi dataset aktif, nama kolom terpilih, dan kode pemodelan Topic Modeling untuk Google Colab.")
    mode = st.radio(
        "Pilih Jenis File .ipynb yang Ingin Diunduh:",
        ["📘 Mode Tutorial Lengkap (Full Code Siap Jalan)",
         "📝 Mode Lembar Kerja Mahasiswa (Fill-in-the-Blank / Tugas)"])
    student_name = st.text_input("Nama Mahasiswa / Kelas:", value="Mahasiswa")
    num_topics = st.slider("Jumlah topik pada notebook", 3, 15, 7)
    filename = ("Tutorial_NLP_Colab.ipynb" if mode.startswith("📘")
                else "Lembar_Kerja_NLP_Colab.ipynb")
    st.markdown("### Unduh File .ipynb")
    st.download_button(
        f"🚀 Export & Unduh {filename}",
        data=build_notebook(data["language"], data["text_column"],
                            int(num_topics), mode, student_name),
        file_name=filename, mime="application/x-ipynb+json", type="primary")
    st.caption("Setelah diunduh, buka Google Colab → pilih File > Upload notebook → pilih file .ipynb ini.")


def main() -> None:
    st.set_page_config(page_title="Topic Modeling Hoaks Komdigi",
                       page_icon="🎓", layout="wide")
    st.sidebar.title("Alur Topic Modeling")
    st.sidebar.markdown(
        "1. **Tahap 1:** Pembacaan Data & Pemetaan Kolom\n"
        "2. **Tahap 2:** *Text Preprocessing*\n"
        "3. **Tahap 3:** Representasi Numerik (BoW & TF-IDF)\n"
        "4. **Tahap 4:** Export `.ipynb` ke Google Colab\n"
        "5. **Tahap 5:** Pemodelan Topik Sesuai Dataset"
    )
    st.sidebar.divider()
    language = st.sidebar.radio("Pilih Bahasa Dataset:", ["Bahasa Indonesia", "Bahasa Inggris"])
    enable_stage5 = st.sidebar.checkbox(
        "Aktifkan Tahap 5 (Pemodelan Sesuai Dataset)", value=True)
    st.sidebar.divider()
    st.sidebar.markdown("### Export ke Google Colab")
    st.sidebar.caption("Tombol unduh notebook lengkap ada di Tahap 4 di bagian bawah halaman.")
    st.title("📊 Aplikasi Topic Modeling Hoaks Komdigi")
    st.write(
        "Aplikasi topic modeling dari Pembacaan Data, Text Preprocessing, "
        "Representasi Numerik (BoW & TF-IDF), sampai Pemodelan Topik "
        "Topic Modeling LDA/NMF yang menyesuaikan dataset Anda, sekaligus "
        "menghasilkan file Jupyter Notebook (.ipynb) untuk Google Colab. "
        "Dataset contoh dan model pretrained berasal dari tugas kelompok "
        "hoaks Komdigi Anggota 1 dan Anggota 2 Revisi."
    )
    data = stage1(language)
    if data is None:
        return
    st.divider()
    data = stage2(data)
    st.divider()
    stage3(data)
    st.divider()
    stage5(data, enable_stage5)
    st.divider()
    stage4(data)


if __name__ == "__main__":
    main()
