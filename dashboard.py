import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import string
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

st.set_page_config(
    page_title="Dashboard Klasifikasi Keluhan IndiHome",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_model():
    model = joblib.load('Model/model_svm_indihome.pkl')
    tfidf = joblib.load('Model/tfidf_vectorizer.pkl')
    return model, tfidf

@st.cache_data
def load_data(filename):
    df = pd.read_csv(filename, encoding='utf-8-sig')

    if 'tanggal' in df.columns:
        df['tanggal_parsed'] = pd.to_datetime(df['tanggal'], errors='coerce')
    return df

@st.cache_resource
def load_stemmer():
    factory = StemmerFactory()
    return factory.create_stemmer()

KAMUS_NORMALISASI = {
    'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'ngga': 'tidak',
    'nggak': 'tidak', 'kagak': 'tidak', 'engga': 'tidak',
    'enggak': 'tidak', 'tdk': 'tidak', 'tak': 'tidak',
    'bgt': 'banget', 'bngt': 'banget', 'bener': 'benar',
    'gimana': 'bagaimana', 'gmn': 'bagaimana', 'knp': 'kenapa',
    'napa': 'kenapa', 'kenap': 'kenapa', 'udah': 'sudah',
    'udh': 'sudah', 'dah': 'sudah', 'sdh': 'sudah',
    'blm': 'belum', 'belom': 'belum', 'lg': 'lagi', 'lgi': 'lagi',
    'aja': 'saja', 'aj': 'saja', 'dr': 'dari', 'dri': 'dari',
    'sm': 'sama', 'tp': 'tapi', 'tpi': 'tapi', 'krn': 'karena',
    'karna': 'karena', 'utk': 'untuk', 'buat': 'untuk', 'jd': 'jadi',
    'jdi': 'jadi', 'sy': 'saya', 'gw': 'saya', 'gua': 'saya',
    'gue': 'saya', 'aq': 'saya', 'aku': 'saya',
    'lu': 'kamu', 'lo': 'kamu', 'min': 'admin', 'mins': 'admin',
    'adm': 'admin', 'cs': 'customer service', 'kak': 'kakak',
    'mas': 'kakak', 'mbak': 'kakak',
    'inet': 'internet', 'wifi': 'internet', 'wifinya': 'internet',
    'lemot': 'lambat', 'lelet': 'lambat', 'lag': 'lambat',
    'ngelag': 'lambat', 'pls': 'tolong', 'plis': 'tolong',
    'please': 'tolong', 'gajelas': 'tidak jelas',
    'gabisa': 'tidak bisa', 'gaada': 'tidak ada', 'gada': 'tidak ada',
    'gbs': 'tidak bisa',
    'konek': 'terhubung', 'conect': 'terhubung', 'connect': 'terhubung',
    'connection': 'koneksi', 'error': 'gangguan', 'eror': 'gangguan',
    'trouble': 'gangguan', 'putus2': 'putus', 'putus-putus': 'putus',
    'sinyalx': 'sinyal', 'gangguanx': 'gangguan',
    'buffering': 'lambat', 'loading': 'lambat',
    'los': 'putus', 'dc': 'putus', 'disconnect': 'putus',
    'dm': 'pesan', 'bales': 'balas', 'dibales': 'dibalas',
    'respon': 'respons', 'respond': 'respons', 'komplain': 'keluhan',
    'komplaint': 'keluhan', 'billing': 'tagihan', 'bill': 'tagihan',
    'cabut': 'putus langganan', 'berhenti': 'putus langganan',
    'isolir': 'isolir',
}

def preprocess_text(teks, stemmer):
    if not isinstance(teks, str):
        return ""
    # Lowercase
    teks = teks.lower()
    # Hapus URL, mention, hashtag, angka, tanda baca, non-ASCII
    teks = re.sub(r'http\S+|www\.\S+', ' ', teks)
    teks = re.sub(r'@\w+', ' ', teks)
    teks = re.sub(r'#', ' ', teks)
    teks = re.sub(r'\d+', ' ', teks)
    teks = teks.translate(str.maketrans('', '', string.punctuation))
    teks = re.sub(r'[^\x00-\x7f]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    # Normalisasi
    kata_list = []
    for k in teks.split():
        kata_list.extend(KAMUS_NORMALISASI.get(k, k).split())
    # Stopword removal
    stop_id = set(stopwords.words('indonesian')) - {'tidak', 'belum', 'kurang', 'sulit', 'jangan', 'bukan', 'tanpa'}
    stop_id = stop_id | {'indihome', 'indihomecare', 'telkom', 'admin', 'kakak', 'mohon', 'tolong', 'saya', 'kamu'}
    kata_list = [k for k in kata_list if k not in stop_id and len(k) > 1]
    # Stemming
    kata_list = [stemmer.stem(k) for k in kata_list]
    return ' '.join(kata_list)

def format_tanggal(nilai):
    tanggal = pd.to_datetime(nilai, errors='coerce')
    if pd.isna(tanggal):
        return "-"
    return tanggal.strftime('%d %b %Y')

def ringkas_tweet(teks, panjang=180):
    teks = re.sub(r'\s+', ' ', str(teks)).strip()
    return teks if len(teks) <= panjang else teks[:panjang].rsplit(' ', 1)[0] + "..."

def buat_respons_ai(kategori, confidence=None):
    pembuka = {
        'Gangguan Jaringan': "Mohon maaf atas gangguan jaringan yang Anda alami. Kami akan bantu cek koneksi dan status layanan di lokasi Anda.",
        'Customer Service': "Mohon maaf jika respons layanan kami belum sesuai harapan. Kami akan bantu teruskan keluhan ini agar segera ditindaklanjuti.",
        'Tagihan': "Mohon maaf atas kendala terkait tagihan. Kami akan bantu verifikasi rincian tagihan dan riwayat pembayaran Anda.",
        'Berhenti Berlangganan': "Kami memahami permintaan Anda terkait penghentian layanan. Kami akan bantu arahkan proses administrasi yang diperlukan.",
        'Pemasangan Baru': "Terima kasih sudah menghubungi kami terkait layanan IndiHome. Kami akan bantu cek proses dan ketersediaan layanan Anda.",
    }
    isi = pembuka.get(
        kategori,
        "Mohon maaf atas kendala yang Anda alami. Kami akan bantu cek dan tindak lanjuti keluhan Anda."
    )
    catatan = ""
    if confidence is not None:
        catatan = f" Sistem mengklasifikasikan keluhan ini sebagai **{kategori}** dengan confidence **{confidence:.1f}%**."
    return f"{isi}{catatan} Silakan kirim nomor layanan, nama pemilik, nomor HP aktif, dan alamat lengkap melalui DM agar tim kami dapat melakukan pengecekan lebih lanjut."

def siapkan_tampilan_tweet(dataframe, maksimal=None):
    kolom = [k for k in ['tanggal', 'username', 'nama', 'label', 'tweet', 'reply', 'retweet', 'like', 'link'] if k in dataframe.columns]
    tampil = dataframe[kolom].copy()
    if 'tanggal' in tampil.columns:
        tampil['tanggal'] = pd.to_datetime(tampil['tanggal'], errors='coerce').dt.strftime('%Y-%m-%d')
    if 'tweet' in tampil.columns:
        tampil['tweet'] = tampil['tweet'].astype(str).apply(lambda x: ringkas_tweet(x, 220))
    if maksimal:
        tampil = tampil.head(maksimal)
    return tampil

def tampilkan_kartu_tweet(dataframe, maksimal=8):
    if dataframe.empty:
        st.info("Tidak ada tweet yang cocok dengan filter.")
        return
    for _, row in dataframe.head(maksimal).iterrows():
        username = row.get('username', '-')
        nama = row.get('nama', '')
        tanggal = format_tanggal(row.get('tanggal', None))
        label = row.get('label', '-')
        tweet = row.get('tweet', '')
        engagement = []
        for kolom, nama_kolom in [('reply', 'Reply'), ('retweet', 'Retweet'), ('like', 'Like')]:
            if kolom in row and pd.notna(row[kolom]):
                engagement.append(f"{nama_kolom}: {int(row[kolom])}")
        with st.container(border=True):
            st.caption(f"{tanggal} | {nama} {username} | {label}")
            st.write(tweet)
            if engagement:
                st.caption(" | ".join(engagement))
            if 'link' in row and pd.notna(row['link']):
                st.link_button("Buka tweet", row['link'])

def hitung_kemiripan_tweet(teks_bersih, prediksi, df, tfidf, stemmer, top_n=5):
    kandidat = df[df['label'] == prediksi].copy()
    if kandidat.empty:
        return pd.DataFrame()
    kandidat['teks_bersih'] = kandidat['tweet'].apply(lambda t: preprocess_text(t, stemmer))
    kandidat = kandidat[kandidat['teks_bersih'].str.strip() != ''].copy()
    if kandidat.empty:
        return pd.DataFrame()
    vektor_input = tfidf.transform([teks_bersih])
    vektor_kandidat = tfidf.transform(kandidat['teks_bersih'])
    kandidat['kemiripan'] = cosine_similarity(vektor_input, vektor_kandidat).flatten()
    return kandidat.sort_values('kemiripan', ascending=False).head(top_n)


st.title("Dashboard Klasifikasi Keluhan Pelanggan IndiHome")
st.caption("Analisis dan Klasifikasi Otomatis Topik Keluhan pada Media Sosial X (Twitter) Menggunakan Support Vector Machine")

# Sidebar
with st.sidebar:
    st.header("Konfigurasi")
    
    nama_file = st.text_input(
        "Nama file dataset CSV:",
        value="keluhan_indihome.csv",
        help="File CSV harus ada di folder yang sama dengan dashboard.py"
    )
    
    st.divider()
    st.markdown("""
    Dashboard ini adalah hasil tugas besar mata kuliah Kecerdasan AI dan Penerapannya.
    
    **Metode:** Support Vector Machine  
    **Sumber data:** Twitter/X (@IndiHomeCare)  
    **Kategori:** 5 topik keluhan
    """)

try:
    model, tfidf = load_model()
    df = load_data(nama_file)
    stemmer = load_stemmer()
    LABEL_VALID = sorted(df['label'].dropna().unique())
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e}")
    st.info("Pastikan file model (.pkl) dan dataset (.csv) ada di folder yang sama dengan dashboard.py")
    st.stop()
except Exception as e:
    st.error(f"Terjadi error: {e}")
    st.stop()

#Layout
tab1, tab4, tab2, tab3, tab5 = st.tabs([
    "Beranda",
    "Detail Dashboard",
    "Prediksi & Respons AI",
    "Tweet Keluhan",
    "Performa Model"
])


# TAB 1: BERANDA
with tab1:
    st.header("Ringkasan Dataset")
    
    # Metric cards di atas
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Tweet", f"{len(df):,}")
    with col2:
        st.metric("Jumlah Kategori", df['label'].nunique())
    with col3:
        if 'tanggal_parsed' in df.columns:
            periode = f"{df['tanggal_parsed'].min().year}–{df['tanggal_parsed'].max().year}"
            st.metric("Periode Data", periode)
        else:
            st.metric("Periode Data", "—")
    with col4:
        kategori_dominan = df['label'].value_counts().idxmax()
        st.metric("Kategori Dominan", kategori_dominan)
    
    st.divider()
    
    # 2 kolom: distribusi + wordcloud
    col_kiri, col_kanan = st.columns([1, 1])
    
    with col_kiri:
        st.subheader("Distribusi Kategori")
        dist = df['label'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 5))
        warna = sns.color_palette('Set2', len(dist))
        bars = ax.barh(dist.index, dist.values, color=warna, edgecolor='black')
        ax.set_xlabel('Jumlah Tweet')
        ax.set_title('Jumlah Tweet per Kategori', fontweight='bold')
        for i, v in enumerate(dist.values):
            ax.text(v + 5, i, str(v), va='center', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col_kanan:
        st.subheader("WordCloud Keseluruhan")
        # Gabung tweet (yang masih raw, untuk kecepatan tidak preprocess ulang)
        # Sebagai approximation, kita ambil kata > 4 karakter untuk hindari noise
        teks_sample = ' '.join(df['tweet'].astype(str).str.lower())
        teks_sample = re.sub(r'http\S+|@\w+|#|\d+', ' ', teks_sample)
        teks_sample = re.sub(r'[^\w\s]', ' ', teks_sample)
        
        # Stopwords ringan untuk display saja
        stop_simple = set(stopwords.words('indonesian'))
        teks_words = [w for w in teks_sample.split() if len(w) > 3 and w not in stop_simple]
        teks_clean = ' '.join(teks_words)
        
        if teks_clean.strip():
            wc = WordCloud(
                width=800, height=500,
                background_color='white',
                colormap='viridis',
                max_words=80,
                collocations=False
            ).generate(teks_clean)
            
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            plt.tight_layout()
            st.pyplot(fig)
    
    st.divider()
    
    # Insight singkat
    st.subheader("Insight Singkat")
    persen_dominan = dist.iloc[0] / dist.sum() * 100
    st.info(f"""
    - Dataset berisi **{len(df):,} tweet keluhan** dari pelanggan IndiHome
    - Kategori **{dist.index[0]}** mendominasi dengan **{persen_dominan:.1f}%** dari total
    - Distribusi kategori tidak seimbang, ditangani dengan `class_weight='balanced'` saat training
    - Periode data mencakup beberapa tahun sehingga representatif
    """)


# TAB 2: PREDIKSI KELUHAN + RESPONS AI
with tab2:
    st.header("Prediksi Kategori dan Respons AI")
    st.markdown("Masukkan tweet keluhan, lalu sistem memprediksi kategori dan membuat contoh respons seolah-olah perusahaan menindaklanjuti keluhan pelanggan.")
    
    # Input area
    contoh_tweet = [
        "Internet saya putus-putus dari kemarin tolong diperbaiki",
        "Kenapa tagihan bulan ini naik tiba-tiba",
        "DM saya dari kemarin tidak dibalas admin",
        "Mau berhenti berlangganan indihome gimana caranya",
        "Wifi saya mati total dari pagi sampai sekarang"
    ]
    
    col_input, col_contoh = st.columns([2, 1])
    
    with col_contoh:
        st.markdown("**Contoh tweet (klik untuk pakai):**")
        for c in contoh_tweet:
            if st.button(f"{c[:40]}...", key=f"btn_{c[:20]}", use_container_width=True):
                st.session_state['tweet_input'] = c
    
    with col_input:
        tweet_input = st.text_area(
            "Ketik tweet keluhan di sini:",
            value=st.session_state.get('tweet_input', ''),
            height=150,
            placeholder="Contoh: Internet saya lemot banget dari kemarin..."
        )
        
        tombol_prediksi = st.button("Prediksi Kategori", type="primary", use_container_width=True)
    
    if tombol_prediksi:
        if not tweet_input.strip():
            st.warning("Silakan masukkan tweet terlebih dahulu!")
        else:
            with st.spinner("Memproses prediksi"):
                # Preprocessing
                teks_bersih = preprocess_text(tweet_input, stemmer)
                
                if not teks_bersih:
                    st.error("Teks terlalu pendek setelah preprocessing, tidak bisa diprediksi.")
                else:
                    # Prediksi
                    vektor = tfidf.transform([teks_bersih])
                    prediksi = model.predict(vektor)[0]
                    
                    # Probabilitas (decision_function untuk SVM)
                    decision = model.decision_function(vektor)[0]
                    kelas = model.classes_
                    
                    # Konversi decision score jadi probabilitas (softmax)
                    exp_scores = np.exp(decision - np.max(decision))
                    probs = exp_scores / exp_scores.sum()
                    
                    #  HASIL UTAMA 
                    st.divider()
                    st.subheader("Hasil Prediksi")
                    
                    confidence = probs[list(kelas).index(prediksi)] * 100
                    
                    col_hasil1, col_hasil2 = st.columns([1, 1])
                    
                    with col_hasil1:
                        st.markdown(f"### Kategori: **{prediksi}**")
                        st.metric("Confidence Score", f"{confidence:.1f}%")
                        
                        # Interpretasi confidence
                        if confidence > 70:
                            st.success("Model sangat yakin dengan prediksi ini")
                        elif confidence > 50:
                            st.info("Model cukup yakin dengan prediksi ini")
                        else:
                            st.warning("Model kurang yakin, pertimbangkan top 3")
                    
                    with col_hasil2:
                        # Bar chart probabilitas semua kategori
                        prob_df = pd.DataFrame({
                            'Kategori': kelas,
                            'Probabilitas': probs * 100
                        }).sort_values('Probabilitas', ascending=True)
                        
                        fig, ax = plt.subplots(figsize=(7, 4))
                        warna = ['#3498DB' if k == prediksi else '#BDC3C7' 
                                for k in prob_df['Kategori']]
                        ax.barh(prob_df['Kategori'], prob_df['Probabilitas'],
                               color=warna, edgecolor='black')
                        ax.set_xlabel('Probabilitas (%)')
                        ax.set_title('Probabilitas per Kategori', fontweight='bold')
                        for i, v in enumerate(prob_df['Probabilitas']):
                            ax.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=9)
                        plt.tight_layout()
                        st.pyplot(fig)

                    st.subheader("Jawaban AI untuk Pelanggan")
                    st.success(buat_respons_ai(prediksi, confidence))
                    st.caption("Respons ini adalah simulasi pemanfaatan AI oleh perusahaan berdasarkan kategori keluhan yang diprediksi.")

                    st.subheader("Tweet Dataset yang Mirip")
                    similar = hitung_kemiripan_tweet(teks_bersih, prediksi, df, tfidf, stemmer)
                    if similar.empty:
                        st.info("Belum ada tweet pembanding yang cukup mirip pada kategori ini.")
                    else:
                        tampil_similar = siapkan_tampilan_tweet(similar)
                        tampil_similar.insert(0, 'kemiripan', similar['kemiripan'].round(3).values)
                        st.dataframe(tampil_similar, use_container_width=True, hide_index=True)
                    
                    #  DETAIL TEKS 
                    with st.expander("Lihat detail preprocessing"):
                        st.markdown("**Teks asli:**")
                        st.code(tweet_input)
                        st.markdown("**Setelah preprocessing:**")
                        st.code(teks_bersih if teks_bersih else "(kosong)")


# TAB 3: TWEET KELUHAN
with tab3:
    st.header("Tweet Keluhan Pelanggan")
    st.markdown("Bagian ini menampilkan tweet asli dari dataset agar dashboard tidak hanya berisi grafik dan metrik.")

    col_filter1, col_filter2, col_filter3 = st.columns([1, 1, 1])
    with col_filter1:
        kategori_tweet = st.selectbox(
            "Filter kategori:",
            options=['Semua'] + LABEL_VALID,
            index=0,
            key="tweet_kategori"
        )
    with col_filter2:
        kata_kunci = st.text_input("Cari kata/kalimat:", placeholder="Contoh: lemot, tagihan, teknisi")
    with col_filter3:
        jumlah_tweet = st.slider("Jumlah tweet:", 5, 100, 20)

    df_tweet = df.copy()
    if kategori_tweet != 'Semua':
        df_tweet = df_tweet[df_tweet['label'] == kategori_tweet].copy()
    if kata_kunci.strip():
        df_tweet = df_tweet[df_tweet['tweet'].astype(str).str.contains(kata_kunci, case=False, na=False)].copy()
    if 'tanggal_parsed' in df_tweet.columns:
        df_tweet = df_tweet.sort_values('tanggal_parsed', ascending=False)

    st.metric("Tweet sesuai filter", f"{len(df_tweet):,}")
    st.divider()

    mode_tampilan = st.radio("Mode tampilan:", ["Kartu tweet", "Tabel data"], horizontal=True)
    if mode_tampilan == "Kartu tweet":
        tampilkan_kartu_tweet(df_tweet, maksimal=jumlah_tweet)
    else:
        st.dataframe(siapkan_tampilan_tweet(df_tweet, jumlah_tweet), use_container_width=True, hide_index=True)


# TAB 4: DETAIL DASHBOARD
with tab4:
    st.header("Detail Dashboard per Kategori")
    st.markdown("Bagian detail memperlihatkan statistik, kata dominan, wordcloud, sampel tweet, dan contoh respons AI untuk kategori tertentu.")
    
    # Filter kategori
    kategori_pilihan = st.selectbox(
        "Pilih kategori untuk dieksplorasi:",
        options=['Semua'] + LABEL_VALID,
        index=0
    )
    
    # Filter data
    if kategori_pilihan == 'Semua':
        df_filter = df.copy()
    else:
        df_filter = df[df['label'] == kategori_pilihan].copy()
    
    st.markdown(f"**Menampilkan {len(df_filter)} tweet** dalam kategori **{kategori_pilihan}**")
    st.divider()

    if len(df_filter) > 0:
        df_filter['panjang'] = df_filter['tweet'].astype(str).str.len()
        df_filter['kata'] = df_filter['tweet'].astype(str).str.split().str.len()
        if 'tanggal_parsed' in df_filter.columns:
            tanggal_min = format_tanggal(df_filter['tanggal_parsed'].min())
            tanggal_max = format_tanggal(df_filter['tanggal_parsed'].max())
        else:
            tanggal_min = tanggal_max = "-"

        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        with col_d1:
            st.metric("Jumlah Tweet", f"{len(df_filter):,}")
        with col_d2:
            st.metric("Rata-rata Karakter", f"{df_filter['panjang'].mean():.0f}")
        with col_d3:
            st.metric("Rata-rata Kata", f"{df_filter['kata'].mean():.0f}")
        with col_d4:
            st.metric("Rentang Tanggal", f"{tanggal_min} - {tanggal_max}")

        st.divider()
    
    # Layout: stats kiri, wordcloud kanan
    col_stats, col_wc = st.columns([1, 1])
    
    with col_stats:
        st.subheader("Statistik")
        if len(df_filter) > 0:
            # Top 10 kata di kategori ini
            st.markdown("**Top 10 kata sering muncul:**")
            teks_kat = ' '.join(df_filter['tweet'].astype(str).str.lower())
            teks_kat = re.sub(r'http\S+|@\w+|#|\d+', ' ', teks_kat)
            teks_kat = re.sub(r'[^\w\s]', ' ', teks_kat)
            stop_simple = set(stopwords.words('indonesian'))
            kata_list = [w for w in teks_kat.split() if len(w) > 3 and w not in stop_simple]
            top10 = Counter(kata_list).most_common(10)
            
            if top10:
                top10_df = pd.DataFrame(top10, columns=['Kata', 'Frekuensi'])
                st.dataframe(top10_df, use_container_width=True, hide_index=True)
    
    with col_wc:
        st.subheader("WordCloud")
        if len(df_filter) > 0:
            teks_wc = ' '.join(df_filter['tweet'].astype(str).str.lower())
            teks_wc = re.sub(r'http\S+|@\w+|#|\d+', ' ', teks_wc)
            teks_wc = re.sub(r'[^\w\s]', ' ', teks_wc)
            stop_simple = set(stopwords.words('indonesian'))
            words = [w for w in teks_wc.split() if len(w) > 3 and w not in stop_simple]
            teks_clean = ' '.join(words)
            
            if teks_clean.strip():
                wc = WordCloud(
                    width=700, height=400,
                    background_color='white',
                    colormap='plasma',
                    max_words=60,
                    collocations=False
                ).generate(teks_clean)
                
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("Tidak cukup kata untuk WordCloud")
    
    st.divider()

    st.subheader("Contoh Respons AI per Kategori")
    if len(df_filter) > 0:
        contoh_keluhan = df_filter['tweet'].iloc[0]
        contoh_label = kategori_pilihan if kategori_pilihan != 'Semua' else df_filter['label'].mode().iloc[0]
        st.write("**Contoh tweet:**")
        st.code(ringkas_tweet(contoh_keluhan, 300))
        st.success(buat_respons_ai(contoh_label))
    else:
        st.info("Tidak ada data untuk membuat contoh respons AI.")

    st.divider()
    
    # Tabel sampel tweet
    st.subheader("Sampel Tweet Detail")
    jumlah_sampel = st.slider("Jumlah tweet ditampilkan:", 5, 50, 15, key="detail_jumlah")
    
    kolom_tampil = ['label', 'tweet']
    if 'tanggal' in df_filter.columns:
        kolom_tampil = ['tanggal', 'label', 'tweet']
    
    sampel = df_filter[kolom_tampil].head(jumlah_sampel)
    if 'tanggal' in sampel.columns:
        sampel['tanggal'] = pd.to_datetime(sampel['tanggal'], errors='coerce').dt.strftime('%Y-%m-%d')
    
    st.dataframe(sampel, use_container_width=True, hide_index=True)


# TAB 5: PERFORMA MODEL
with tab5:
    st.header("Performa Model SVM")
    st.markdown("Evaluasi model pada data testing (20% dari dataset).")
    
    # Lakukan preprocessing untuk evaluasi (dengan progress bar)
    @st.cache_data
    def hitung_evaluasi(_df, _stemmer):
        """Hitung metrik evaluasi - di-cache agar tidak diulang."""
        # Preprocess semua tweet (atau sample untuk kecepatan)
        teks_bersih = _df['tweet'].apply(lambda t: preprocess_text(t, _stemmer))
        df_eval = pd.DataFrame({
            'teks': teks_bersih,
            'label': _df['label']
        })
        df_eval = df_eval[df_eval['teks'].str.strip() != ''].reset_index(drop=True)
        
        # Transform & split (random_state sama dengan training)
        X = tfidf.transform(df_eval['teks'])
        y = df_eval['label']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        y_pred = model.predict(X_test)
        akurasi = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
        labels = sorted(y.unique())
        
        return akurasi, report, cm, labels
    
    with st.spinner("Menghitung metrik evaluasi (preprocessing data)..."):
        akurasi, report, cm, label_list = hitung_evaluasi(df, stemmer)
    
    # Metric cards untuk metrik utama
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Akurasi", f"{akurasi*100:.2f}%")
    with col_m2:
        st.metric("Macro F1-Score", f"{report['macro avg']['f1-score']*100:.2f}%")
    with col_m3:
        st.metric("Macro Precision", f"{report['macro avg']['precision']*100:.2f}%")
    with col_m4:
        st.metric("Macro Recall", f"{report['macro avg']['recall']*100:.2f}%")
    
    st.divider()
    
    # Confusion Matrix + Tabel Metrik
    col_cm, col_table = st.columns([1, 1])
    
    with col_cm:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=label_list, yticklabels=label_list, ax=ax,
                   cbar_kws={'label': 'Jumlah Prediksi'})
        ax.set_ylabel('Label Sebenarnya')
        ax.set_xlabel('Label Prediksi')
        ax.set_title('Confusion Matrix', fontweight='bold')
        plt.xticks(rotation=30, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        
        st.caption("Diagonal = prediksi benar. Di luar diagonal = kesalahan.")
    
    with col_table:
        st.subheader("Metrik per Kategori")
        # Buat tabel rapi dari classification_report
        rows = []
        for label in label_list:
            if label in report:
                rows.append({
                    'Kategori': label,
                    'Precision': f"{report[label]['precision']*100:.1f}%",
                    'Recall': f"{report[label]['recall']*100:.1f}%",
                    'F1-Score': f"{report[label]['f1-score']*100:.1f}%",
                    'Support': int(report[label]['support'])
                })
        
        metrik_df = pd.DataFrame(rows)
        st.dataframe(metrik_df, use_container_width=True, hide_index=True)
        
        st.markdown("**Penjelasan metrik:**")
        st.caption("""
        - **Precision**: dari yang diprediksi kategori X, berapa % yang benar
        - **Recall**: dari yang sebenarnya kategori X, berapa % berhasil ditemukan
        - **F1-Score**: rata-rata harmonik precision dan recall
        - **Support**: jumlah tweet di kategori tersebut (data testing)
        """)
    
    st.divider()
    
    # Interpretasi & insight
    st.subheader("Interpretasi Hasil")
    
    # Cari kategori dengan F1 terbaik dan terburuk
    f1_per_kelas = {l: report[l]['f1-score'] for l in label_list if l in report}
    best_kat = max(f1_per_kelas, key=f1_per_kelas.get)
    worst_kat = min(f1_per_kelas, key=f1_per_kelas.get)
    
    st.markdown(f"""
    - Model mencapai akurasi keseluruhan **{akurasi*100:.2f}%**
    - Kategori dengan performa terbaik: **{best_kat}** (F1: {f1_per_kelas[best_kat]*100:.1f}%)
    - Kategori dengan performa terlemah: **{worst_kat}** (F1: {f1_per_kelas[worst_kat]*100:.1f}%)
    - Performa rendah biasanya disebabkan: jumlah data sedikit, batas kategori ambigu,
      atau pola bahasa yang mirip dengan kategori lain
    """)
