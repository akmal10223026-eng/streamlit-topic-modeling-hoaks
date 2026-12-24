# Streamlit Topic Modeling Hoaks Komdigi

Aplikasi NLP khusus **Topic Modeling** untuk tugas
kelompok, mengikuti alur tampilan referensi bertahap: satu halaman panjang
Tahap 1, Tahap 2, Tahap 3, Tahap 5, lalu Tahap 4.

Dataset contoh berasal dari Anggota 1 (scraping API Komdigi dan
preprocessing, 1.535 artikel). Model pretrained berasal dari Anggota 2
Revisi (LDA gensim dan NMF TF-IDF, K=7; coherence c_v LDA 0,3756 dan
NMF 0,4613).

## Isi paket

- `app.py` — aplikasi Streamlit.
- `requirements.txt` — daftar paket Python.
- `data/dataset_preprocessing_hoaks_komdigi_2026.csv` — dataset contoh.
- `models/` — dictionary, model LDA, model NMF, TF-IDF vectorizer, dan
  visualisasi pyLDAvis dari Anggota 2 Revisi.

## Alur aplikasi

1. **Tahap 1: Pembacaan Dataset & Konfigurasi Kolom** — dataset contoh
   hoaks Komdigi atau unggahan .txt/.csv/.xlsx, unduh dataset contoh,
   konfigurasi kolom, pratinjau, analisis kesesuaian topic modeling, dan
   tutorial kode Colab.
2. **Tahap 2: Text Preprocessing** — cleansing, normalisasi slang,
   stopword removal, stemming Sastrawi, tabel tahapan per dokumen, dan
   perbandingan before-after.
3. **Tahap 3: Representasi Numerik** — matriks BoW, TF, DF-IDF, TF-IDF
   dengan pilihan rumus teori atau scikit-learn, plus bedah hitungan manual.
4. **Tahap 5: Pemodelan Topik** — pilih LDA atau NMF, atur jumlah
   topik (default 7) dan kata kunci per topik (default 5), lihat kartu
   topik dan tabel dokumen dengan topik dominan. Ada juga model pretrained
   kelompok, coherence, pyLDAvis, dan coba teks baru.
5. **Tahap 4: Export .ipynb** — unduh notebook mode tutorial lengkap atau
   lembar kerja untuk Google Colab.

Aplikasi ini sengaja hanya berisi Topic Modeling, tanpa model sentimen,
spam, translasi, summarization, dan chatbot, karena tugas kelompok hanya
topic modeling.

## Menjalankan lokal

Install paket dari `requirements.txt`, lalu jalankan `app.py` dengan
Streamlit dari folder paket ini.

## Deploy online

Upload seluruh isi paket ini ke repository GitHub, termasuk folder `data`
dan `models`, lalu deploy di Streamlit Community Cloud dengan main file
`app.py`.

## Catatan metodologis

Artefak pretrained Anggota 2 Revisi dilatih dari 703 dokumen terfilter
20–100 kata dengan stopword Inggris dan lemmatisasi spaCy Inggris, bukan
langsung dari `tokens_stemmed` Anggota 1. Karena itu kata platform seperti
sosial, medium, video, dan facebook mendominasi banyak topik. Sebutkan
keterbatasan ini di laporan. Distribusi topik bukan deteksi hoaks dan
bukan vonis benar atau salah.
