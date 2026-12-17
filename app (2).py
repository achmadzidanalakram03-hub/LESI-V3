import ast
import base64
import hashlib
import hmac
import html
import io
import json
import os
import random
import secrets
import sqlite3
import uuid
import zipfile
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps

try:
    import altair as alt
except Exception:
    alt = None

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from groq import Groq
except Exception:
    Groq = None


# ============================================================
# 1. KONFIGURASI, KONSTANTA KLINIS & INISIALISASI GROQ AI
# ============================================================
APP_NAME = "MAMMOUTH"
APP_TAGLINE = "Clinical Decision Support System · Skrining Lesi Rongga Mulut"
APP_VERSION = "3.3.0"
AI_PIPELINE_VERSION = "photo-first-dual-agent-v2"
KNOWLEDGE_VERSION = "ppk-ipm-2020-v2"

DATA_DIR = Path("mammouth_data")
IMG_DIR = DATA_DIR / "images"
DB_FILE = DATA_DIR / "mammouth.db"
LEGACY_DB = Path("mammouth.db")

MODEL_FILES: dict[str, list[str]] = {
    "YOLOv8": ["best.onnx", "yolov8.onnx"],
    "YOLOv11": ["yolo11.onnx", "best_v11.onnx"],
}

LEGACY_LABELS = [
    'karies', 'ulkus traumatikus', 'stain calculus', 'coated tongue',
    'cheek biting', 'torus', 'gingivitis', 'mukosa normal',
]
DEMO_LABELS = ['BHT', 'ColdS', 'Geo-tongue', 'HZ', 'MRG', 'Major-SA', 'NicS', 'OCA', 'OHL', 'OLP', 'OPMD', 'Scall-tongue', 'Stom-Aph', 'Candidiasis', 'Fissured', 'Pharyngitis', 'Healthy-bucal', 'Healthy-labial', 'Healthy-palate', 'Healthy-pharyng', 'Healthy-tongue', 'Healthy-ventral', 'Others']

URGENCY_RANK = {
    "Rendah": 1,
    "Sedang": 2,
    "Sedang–Tinggi": 3,
    "Tinggi": 4,
}
RANK_URGENCY = {v: k for k, v in URGENCY_RANK.items()}

LESION_INFO: dict[str, dict[str, str]] = {
    "karies": {
        "nama_klinis": "Karies Dentis (Dental Caries)",
        "awam": "Gigi berlubang / demineralisasi jaringan keras gigi",
        "urgensi": "Sedang",
        "deskripsi": "Kerusakan progresif jaringan keras gigi (email, dentin, sementum) akibat aktivitas asam dari fermentasi karbohidrat oleh biofilm bakteri kariogenik.",
        "etiologi": "Interaksi multifaktorial antara bakteri kariogenik (Streptococcus mutans, Lactobacillus), substrat karbohidrat fermentable, kerentanan host, dan waktu.",
        "tatalaksana": "Evaluasi kedalaman kavitas dan vitalitas pulpa. Restorasi konservatif (GIC/resin komposit) pada karies dentin tanpa keterlibatan pulpa, atau terapi pulpa bila terdapat pulpitis.",
        "banding": "Hipoplasia email, fluorosis, diskolorasi ekstrinsik, erosi/abrasi servikal.",
        "red_flag": "Nyeri spontan berdenyut malam hari, pembengkakan ekstraoral/vestibulum, demam, atau trismus (tanda infeksi odontogenik menyebar).",
    },
    "ulkus traumatikus": {
        "nama_klinis": "Ulkus Traumatikus (Traumatic Ulcer)",
        "awam": "Sariawan akibat gesekan, tergigit, atau iritasi mekanis",
        "urgensi": "Sedang–Tinggi",
        "deskripsi": "Hilangnya kontinuitas epitel mukosa oral yang menembus membrana basalis akibat trauma mekanis, termal, atau kimiawi akut maupun kronis.",
        "etiologi": "Tergigit tidak sengaja, tepi restorasi/gigi tajam, cengkeram gigi tiruan yang menekan, atau iritasi makanan/bahan kimia.",
        "tatalaksana": "Eliminasi faktor penyebab trauma (smoothing tepi tajam/penyesuaian protesa), analgesik/antiinflamasi topikal, dan evaluasi ulang dalam 14 hari.",
        "banding": "Stomatitis aftosa rekuren (SAR), karsinoma sel skuamosa oral (OSCC), ulkus tuberkulosis/sifilitik.",
        "red_flag": "Ulkus soliter indurasi (tepi mengeras) yang tidak sembuh lebih dari 2 minggu setelah faktor trauma dihilangkan — wajib rujuk untuk biopsi.",
    },
    "stain calculus": {
        "nama_klinis": "Kalkulus & Diskolorasi Ekstrinsik (Dental Calculus & Stain)",
        "awam": "Karang gigi dan noda permukaan gigi",
        "urgensi": "Rendah",
        "deskripsi": "Deposit plak bakteri yang mengalami mineralisasi (kalsium fosfat) pada permukaan mahkota maupun akar gigi, sering disertai pigmentasi ekstrinsik.",
        "etiologi": "Akumulasi plak supragingiva dan subgingiva yang tidak terbersihkan secara optimal serta presipitasi mineral saliva/cairan sulkus gingiva.",
        "tatalaksana": "Scaling supragingiva dan subgingiva (ultrasonik/manual), polishing, serta edukasi kontrol plak (teknik menyikat gigi dan flossing).",
        "banding": "Diskolorasi intrinsik (tetrasiklin, nekrosis pulpa), karies terhenti (arrested caries).",
        "red_flag": "Disertai kegoyangan gigi derajat lanjut, poket periodontal dalam (>5 mm), atau eksudat purulen dari sulkus.",
    },
    "coated tongue": {
        "nama_klinis": "Coated Tongue (Lidah Berselaput)",
        "awam": "Lapisan putih/kekuningan pada permukaan punggung lidah",
        "urgensi": "Rendah",
        "deskripsi": "Penumpukan debris sel epitel deskuamasi, sisa makanan, dan mikroorganisme di antara papila filiformis pada dorsum lidah.",
        "etiologi": "Higiene oral kurang, diet lunak, dehidrasi/xerostomia, bernapas melalui mulut, merokok, atau kondisi demam.",
        "tatalaksana": "Pembersihan dorsum lidah secara rutin menggunakan tongue scraper/sikat lembut, peningkatan hidrasi, dan evaluasi aliran saliva.",
        "banding": "Kandidiasis pseudomembranosa akut (thrush), oral hairy leukoplakia, leukoplakia homogen.",
        "red_flag": "Plak putih tidak dapat dikerok, berdarah saat dikerok disertai rasa terbakar hebat, atau menetap pada pasien imunokompromais/perokok berat.",
    },
    "cheek biting": {
        "nama_klinis": "Morsicatio Buccarum (Chronic Cheek Biting)",
        "awam": "Kebiasaan menggigit mukosa pipi bagian dalam",
        "urgensi": "Rendah",
        "deskripsi": "Lesi friksional jinak pada mukosa bukal akibat kebiasaan parafungsi mengunyah atau menggigit mukosa secara berulang, tampak sebagai area putih keabuan dengan permukaan kasar/terkelupas.",
        "etiologi": "Kebiasaan parafungsi terkait stres psikologis, maloklusi, atau cusp gigi posterior yang tajam.",
        "tatalaksana": "Edukasi dan habit breaking, evaluasi kontak oklusal/cusp tajam, serta pertimbangan night guard bila berkaitan dengan bruxism.",
        "banding": "Linea alba, kandidiasis, leukoplakia, lichen planus oral.",
        "red_flag": "Lesi berubah menjadi massa eksofitik, indurasi, atau ulserasi dalam yang tidak membaik setelah kebiasaan dihentikan.",
    },
    "torus": {
        "nama_klinis": "Torus Palatinus / Torus Mandibularis",
        "awam": "Penonjolan tulang jinak pada langit-langit atau rahang bawah",
        "urgensi": "Rendah",
        "deskripsi": "Eksostosis tulang kortikal jinak yang tumbuh lambat, dilapisi mukosa normal yang tipis, terletak di garis tengah palatum durum atau aspek lingual mandibula.",
        "etiologi": "Faktor genetik dan respons fungsional terhadap tekanan mastikasi.",
        "tatalaksana": "Umumnya tidak memerlukan tindakan (observasi dan reassurance). Eksisi bedah hanya diindikasikan bila mengganggu pembuatan gigi tiruan, fonasi, atau sering mengalami trauma ulserasi.",
        "banding": "Fibroma iritasi, abses palatal, tumor kelenjar saliva minor, osteoma.",
        "red_flag": "Pertumbuhan cepat, nyeri spontan tanpa trauma, parestesia, atau ulserasi kronis pada mukosa di atasnya.",
    },
    "gingivitis": {
        "nama_klinis": "Gingivitis Induksi Plak (Plaque-Induced Gingivitis)",
        "awam": "Radang gusi (gusi kemerahan, bengkak, mudah berdarah)",
        "urgensi": "Sedang",
        "deskripsi": "Inflamasi jaringan gingiva yang bersifat reversibel tanpa disertai kehilangan perlekatan klinis (clinical attachment loss) maupun resorpsi tulang alveolar.",
        "etiologi": "Akumulasi biofilm plak bakteri di sepanjang margin gingiva, dapat diperberat oleh faktor sistemik (hormonal, obat-obatan, diabetes).",
        "tatalaksana": "Scaling dan profilaksis profesional, instruksi higiene oral (DHE), serta evaluasi ulang indeks perdarahan gingiva (BOP).",
        "banding": "Periodontitis kronis/agresif, gingivitis ulseratif nekrotikans (NUG), pembesaran gingiva akibat obat.",
        "red_flag": "Nekrosis papila interdental dengan nyeri hebat dan halitosis khas (NUG), atau perdarahan gingiva spontan tanpa provokasi (evaluasi kelainan hematologis).",
    },
    "mukosa normal": {
        "nama_klinis": "Mukosa Oral Normal / Variasi Anatomis Normal",
        "awam": "Jaringan lunak mulut dalam batas normal",
        "urgensi": "Rendah",
        "deskripsi": "Jaringan mukosa rongga mulut tampak sehat dengan warna merah muda merata, permukaan lembap, dan tanpa tanda patologi visual.",
        "etiologi": "Kondisi fisiologis normal atau variasi anatomis normal (mis. Fordyce granules, linea alba ringan).",
        "tatalaksana": "Pertahankan kebersihan rongga mulut dan lakukan pemeriksaan gigi rutin setiap 6 bulan.",
        "banding": "Lesi dini subklinis yang memerlukan palpasi atau pemeriksaan penunjang.",
        "red_flag": "Apabila pasien tetap mengeluhkan nyeri, rasa terbakar, atau benjolan yang teraba namun tidak tampak pada foto, tetap lakukan pemeriksaan klinis langsung.",
    },
}



# ============================================================
# 1B. BASIS PENGETAHUAN PPK IPM 2020 & 23 KELAS AKTIF (EMBEDDED)
# ============================================================
PPK_IPM_SOURCE: dict[str, Any] = {'judul': 'Panduan Praktik Klinis Ilmu Penyakit Mulut', 'edisi': 'Edisi ke-1', 'penyusun': 'Kolegium Ilmu Penyakit Mulut Indonesia & Ikatan Spesialis Penyakit Mulut Indonesia (ISPMI)', 'penerbit': 'Pengurus Besar Persatuan Dokter Gigi Indonesia (PB PDGI)', 'tahun': 2020, 'cetakan': 'Cetakan Pertama, November 2020', 'jumlah_halaman': '465 halaman', 'isbn': '978-602-70470-5-1', 'nama_file_sumber': 'Buku_PPK_IPM2020 (1).pdf', 'sitasi_singkat': 'PPK IPM Edisi ke-1 (PB PDGI, 2020)', 'sitasi_lengkap': 'Kolegium Ilmu Penyakit Mulut Indonesia, Ikatan Spesialis Penyakit Mulut Indonesia. Panduan Praktik Klinis Ilmu Penyakit Mulut. Edisi ke-1. Pengurus Besar Persatuan Dokter Gigi Indonesia; 2020. ISBN: 978-602-70470-5-1.', 'editor': ['Prof. Rahmi Amtha, drg., MDS, Sp.PM., Ph.D. (FKG Universitas Trisakti)', 'Indrayadi Gunardi, drg., Sp.PM. (FKG Universitas Trisakti)', 'Dr. Remita Adya Prasetyo, drg., Sp.PM. (RSUD Dr. Soetomo, Surabaya)', 'Dr. Armelia Sari Widyarman, drg., M.Biomed. (FKG Universitas Trisakti)', 'Ade Puspa Sari, drg., Sp.PM. (RSUP Dr. Mohammad Hoesin Palembang)', 'Dwi Ariani, drg., Sp.PM. (FKG Universitas Prof. Dr. Moestopo (B))'], 'jumlah_penyakit_daftar_isi': 123}

PPK_FULL_ENTRIES: dict[str, dict[str, Any]] = {'actinic cheilitis': {'no_ppk': 1, 'kode_ppk': '0001/PPK IPM/1/2020', 'halaman_buku': '1-3', 'nama_klinis': 'Actinic Cheilitis / Actinic Keratosis / Solar Cheilitis', 'sinonim': ['Solar cheilitis', 'Solar cheilosis', 'Actinic keratosis'], 'icd_10': 'L 57.0 Actinic keratosis', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation'], 'kategori': 'OPMD & Lesi Bibir', 'urgensi': 'Sedang-Tinggi', 'ikon': '☀️', 'deskripsi': 'Lesi pada bibir yang umumnya disebabkan oleh paparan kronis sinar matahari. Lesi ini merupakan kondisi OPMD (oral potential malignant disorder).', 'anamnesis_ppk': ['Bibir terasa kering, pecah-pecah dan menebal, sering terjadi pada bibir bawah.', 'Ada rasa nyeri dan/atau sensitif.', 'Riwayat paparan kronik sinar matahari.', 'Riwayat actinic cheilitis sebelumnya.', 'Riwayat xeroderma pigmentosum atau penyakit imunosupresi memanjang.', 'Riwayat merokok.'], 'gejala_klinis': ['Lebih dari 90% kasus terjadi pada vermillion border bibir bawah.', 'Bibir tampak kering, terkelupas, rapuh (fragile), pecah-pecah.', 'Tampak lesi krusta, erosi atau ulser; dapat terbentuk papul dan menebal.', 'Area lesi berwarna putih atau kuning dengan batas tidak jelas pada vermillion border.', 'Jarang bengkak dan tidak tampak eritema; dapat menyerupai leukoplakia atau eritroleukoplakia.', 'Lesi awal tampak pucat, halus, dan/atau fisur kering lalu berkembang menjadi kasar, terkelupas, papul keratotik dan ulser.'], 'patofisiologi': 'Radiasi sinar ultraviolet B (UVB) menginduksi kerusakan DNA dan perubahan morfologi keratinosit, memicu mutasi gen pengatur proliferasi sel termasuk TP53 sehingga meningkatkan risiko keganasan. Kondisi ini ireversibel dan berpotensi menjadi keganasan. Faktor risiko meliputi paparan sinar matahari kronis, infeksi Beta HPV, xeroderma pigmentosum, imunosupresi memanjang, perokok, alkohol, usia pertengahan, dan kulit terang.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis.', 'Memenuhi kriteria pemeriksaan klinis.', 'Memenuhi kriteria pemeriksaan penunjang.'], 'diagnosis_banding': ['Cheilitis exfoliative', 'Cheilitis glandularis', 'Karsinoma sel skuamosa', 'Leukoplakia', 'Eritroleukoplakia'], 'pemeriksaan_penunjang': ['Pemeriksaan histopatologi'], 'rekomendasi': 'Rujukan medik ke dokter spesialis bedah onkologi bila lesi menunjukkan displasia. Rujukan medik ke dokter spesialis kulit dan kelamin untuk terapi lesi di bibir. Aplikasi topikal tabir surya untuk pencegahan lesi bertambah parah.', 'kie': ['Edukasi mengenai penyakit.', 'Edukasi mengenai faktor predisposisi.', 'Edukasi rencana perawatan dan efek sampingnya.', 'Edukasi gizi dan pola makan.', 'Edukasi gaya hidup sehat.', 'Edukasi menjaga kebersihan rongga mulut.'], 'prognosis': 'Sedang. Mayoritas lesi akan regresi: >50% lesi tidak muncul kembali setelah 1 tahun terapi; 70% lesi tidak muncul kembali setelah 5 tahun terapi.', 'keberhasilan_perawatan': 'Lesi secara klinis hilang.', 'daftar_pustaka_ppk': ['Farah CS, et al. 2019. Contemporary Oral Medicine. A Comprehensive Approach to Clinical Practice. Australia: Springer.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'angina bulosa hemorhagik': {'no_ppk': 2, 'kode_ppk': '0002/PPK IPM/1/2020', 'halaman_buku': '5-6', 'nama_klinis': 'Angina Bulosa Hemorhagik', 'sinonim': ['Angina Bullosa Hemorrhagica'], 'icd_10': 'S00.522 Blister non-thermal of oral cavity', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.2 Diagnostic procedure'], 'kategori': 'Lesi Vesikulobulosa', 'urgensi': 'Sedang', 'ikon': '🩸', 'deskripsi': 'Lesi bulosa berwarna merah kehitaman berisi darah pada mukosa mulut. (Teks asli PPK IPM 2020 mencatat: kelainan genetik autosomal dominan atau resesif yang ditandai dengan lesi bulosa, berwarna merah kehitaman, berisi darah.)', 'anamnesis_ppk': ['Usia 50-60 tahun.', 'Pasien mengeluhkan benjolan lunak berwarna merah kehitaman di mukosa mulut.', 'Tidak sakit, namun dapat disertai ketidaknyamanan.', 'Penyebab tidak diketahui dan sembuh dalam beberapa minggu.'], 'gejala_klinis': ['Bulosa berwarna merah kehitaman, berisi darah.', 'Paling sering di palatum mole; dapat juga di bukal dan lidah.', 'Jumlah soliter atau multipel.', 'Histopatologik tampak blister sub-epitel disertai sel-sel inflamasi.'], 'patofisiologi': 'Etiologi belum diketahui. Faktor predisposisi: kelainan genetik autosomal dominan atau resesif, pemakaian steroid inhaler jangka panjang, dan diabetes melitus (DM).', 'kriteria_diagnosis': ['Bulosa berwarna merah kehitaman berisi darah di palatum mole, bukal, atau lidah.', 'Jumlah soliter/multipel dan tidak sakit.'], 'diagnosis_banding': ['Mucous membrane pemfigoid', 'Immune thrombocytopenic purpura'], 'pemeriksaan_penunjang': ['Pemeriksaan darah rutin untuk melihat kadar trombosit.', 'Pemeriksaan histopatologi.'], 'rekomendasi': 'Medikasi: (1) Obat kumur anestetikum sebelum makan; (2) Obat kumur antiseptik setelah makan; (3) Corticosteroid short acting. Bekerjasama dengan dokter spesialis terkait.', 'kie': ['Menjelaskan mengenai penyakit beserta diagnosisnya.', 'Menjelaskan kemungkinan faktor pemicu kondisi rongga mulut.', 'Menjelaskan kemungkinan yang memperberat keluhan.', 'Edukasi mengenai higiene oral.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Hilangnya keluhan subjektif dan perbaikan kondisi klinis.', 'daftar_pustaka_ppk': ['Michael AO, Lewis Richard CK. 2012. Jordan, Oral Medicine: A Colour Handbook 2nd Ed. Manson Publishing Ltd.', 'Laskaris. 1994. Colour Atlas of Oral Disease. Thieme. New York.', 'Rai S, Kaur M, Goel S. 2012. Angina Bullosa Hemorrhagica: Report of Two Cases. Indian J Dermatol. Nov-Dec; 57(6): 503.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'angioneurotic edema': {'no_ppk': 3, 'kode_ppk': '003/PPK IPM/1/2020', 'halaman_buku': '7-9', 'nama_klinis': 'Angioneurotic Edema (Angioedema)', 'sinonim': ['Angioedema', "Quincke's edema", 'Giant urticaria'], 'icd_10': 'T78.3 Acquired Angioneurotic Oedema; D84.1 Hereditary Angioneurotic Oedema', 'icd_9': ['89.31 Diagnostic Interview, Consultation, and Evaluation'], 'kategori': 'Imunologi & Kegawatdaruratan', 'urgensi': 'Tinggi (Potensi Darurat)', 'ikon': '🚨', 'deskripsi': 'Edema yang melibatkan jaringan ikat submukosa dan subkutan yang bertahan hingga 12 jam dan dapat kambuh. Terdapat dua tipe: herediter dan acquired angioedema.', 'anamnesis_ppk': ['Bengkak pada bibir, wajah, dan kadang lidah; disertai gatal, nyeri, sensasi tertusuk jarum atau tidak nyaman.', 'Lesi muncul setelah kontak alergen (makanan, obat ACE inhibitor & NSAID, lateks), gigitan serangga/sengatan lebah.', 'Onset akut bila terjadi <1 jam dan melambat dalam beberapa jam sampai 1-2 hari.', 'Riwayat angioedema sebelumnya (rekuren), penyakit autoimun, dan riwayat keluarga.'], 'gejala_klinis': ['Pembengkakan halus, licin, asimetris, difus, edematous pada bibir dan dasar mulut.', 'Dapat menjalar ke laring menyebabkan penyumbatan pernapasan.', 'Gejala penyerta: urtikaria, konjungtivitis, rinitis, suara serak, rasa tercekik, sulit menelan, mual, muntah, asites, nyeri perut.'], 'patofisiologi': 'Dipicu reaksi alergi tipe I, terutama true food allergy yang dikonsumsi.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis.', 'Memenuhi kriteria pemeriksaan klinis.'], 'diagnosis_banding': ['Selulitis', 'Cheilitis granulomatosa', 'Cheilitis glandularis'], 'pemeriksaan_penunjang': ['Pemeriksaan Darah Lengkap.', 'Pemeriksaan Alergi (Skin Prick Test).', 'Pemeriksaan IgE total & IgE spesifik.', 'Radio Allergo Sorbent Test (RAST).'], 'rekomendasi': 'Farmakologis: antihistamin; kortikosteroid sistemik bila penurunan fungsi pernapasan/urtikaria; kasus berat epinefrin 1:1000 sebanyak 0,5 ml IM dapat diulang tiap 10 menit hingga membaik. Non-farmakologis: hentikan agen penyebab; pada kegawatdaruratan beri oksigen, posisi kaki lebih tinggi dari jantung, bebaskan jalan napas, cairan IV, dan rujuk ke fasilitas kesehatan lebih lengkap.', 'kie': ['Penjelasan tentang penyakit dan penyebabnya.', 'Hindari faktor pencetus.', 'Menjalankan terapi sesuai tatalaksana.', 'Segera mencari pertolongan apabila kondisi memburuk.'], 'prognosis': 'Baik jika teratasi segera; buruk jika berlanjut mengancam nyawa.', 'keberhasilan_perawatan': 'Pembengkakan berkurang, gejala gatal dan/atau sakit hilang.', 'daftar_pustaka_ppk': ["Glick M. 2015. Burket's Oral Medicine, 12th ed. People Medical Publishing, Philadelphia (USA).", 'Ghom A, Mhaske S. 2009. Textbook of Oral Pathology. Jaypee Brother Medical Publishing, New Delhi, pp. 181-182.', 'Philip BA, Olutayo CA. 2009. ACE-I induced angioedema: a case report and review of literature.', 'Guo C, Settipane RA. 2016. Rhode Island Medical Journal.', "Marx J, Hockberger R, Walls R. 2009. Rosen's Emergency Medicine, 7th ed. Mosby.", 'Kaplan AP. 2008. Angioedema. WAO Journal. 103-113.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'angular cheilitis': {'no_ppk': 4, 'kode_ppk': '0004/PPK IPM/1/2020', 'halaman_buku': '11-13', 'nama_klinis': 'Angular Cheilitis', 'sinonim': ['Angular stomatitis', 'Perleche', 'Cheilodynia'], 'icd_10': 'K 13.0 Diseases of lips', 'icd_9': ['89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity', '93.57 Application of Other Wound Dressing'], 'kategori': 'Infeksi & Lesi Bibir', 'urgensi': 'Rendah-Sedang', 'ikon': '👄', 'deskripsi': 'Kondisi peradangan berupa eritema, erosi, retakan atau belahan (fisura), yang melibatkan satu atau kedua sudut mulut.', 'anamnesis_ppk': ['Rasa sakit terbakar atau terdapat luka pada sudut mulut sehingga sulit membuka mulut.'], 'gejala_klinis': ['Fisura, ulserasi, atau pecah-pecah/cracking pada sudut mulut.', 'Dapat dikelilingi area kemerahan, depigmentasi, atau deskuamasi epitel.'], 'patofisiologi': 'Multifaktor: infeksi Candida albicans, defisiensi B12 dan zat besi, penurunan dimensi vertikal, atopi, trauma mekanis, usia lanjut hipotonus, DM, anak berkebutuhan khusus, dan xerostomia. Empat patogenesis: trauma (menjilat bibir/paska tindakan), defisiensi B12/anemia, penurunan dimensi vertikal (penumpukan saliva memicu infeksi oportunistik), dan defisiensi imunitas.', 'kriteria_diagnosis': ['Lesi fisura, ulserasi, krusta dengan tepi eritema pada sudut mulut bilateral/unilateral.'], 'diagnosis_banding': ['Herpes labialis'], 'pemeriksaan_penunjang': ['Uji mycological smear (KOH 10%/PAS/kultur) bila dicurigai infeksi Candida.', 'Pemeriksaan hematologi bila tidak merespons perawatan standar.'], 'rekomendasi': 'Eliminasi faktor etiologi (koreksi dimensi vertikal gigi tiruan, perawatan mulut kering, koreksi nutrisi, OH). Kasus idiopatik: pelembab bibir vaselin/petroleum jelly 1-2x/hari + multivitamin p.o. 1x/hari. Kombinasi jamur/bakteri: mupirocin/fusidic acid atau miconazole 2% topikal 2-3x/hari selama 10 hari. Antiseptik: kumur klorheksidin glukonat 0,2%.', 'kie': ['Meningkatkan oral hygiene.', 'Menghentikan kebiasaan buruk menjilat bibir.', 'Minum multivitamin serta perbanyak sayur dan buah.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Perbaikan klinis dan nyeri berkurang hingga hilang.', 'daftar_pustaka_ppk': ["Cawson RA and Odell EW. 2002. Cawson's Essential of Oral Pathology and Oral Medicine, 7th Ed.", 'Ghom et al. 2014. Textbook of Oral Medicine, 3rd ed. New Delhi: Jaypee Brothers Medical Publishers.', "Glick M & Ship JA. 2015. Burket's Oral Medicine, 12th edn, BC Decker, Hamilton.", 'Gandolfo S, Scully C, Carrozzo M. 2006. Oral Medicine 2nd ed. London: Elsevier Ltd.', 'Scully C. 2013. Oral and Maxillofacial Medicine, Third ed, Churchill Livingstone Elsevier, London.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'ankyloglossia': {'no_ppk': 5, 'kode_ppk': '0005/PPK IPM/1/2020', 'halaman_buku': '15-16', 'nama_klinis': 'Ankyloglossia (Tongue Tie)', 'sinonim': ['Tongue tie', 'Lingual frenata', 'Adherent tongue'], 'icd_10': 'Q 38.1 Ankyloglosia', 'icd_9': ['89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity', '25.92 Lingual frenectomy'], 'kategori': 'Varian Anatomis & Kongenital', 'urgensi': 'Rendah', 'ikon': '👅', 'deskripsi': 'Anomali kongenital yang ditandai dengan perlekatan frenulum yang pendek pada ventral lidah, sehingga membuat pergerakan lidah terbatas.', 'anamnesis_ppk': ['Kesulitan berbicara huruf t, d, z, s, th, r atau tidak dapat menjulurkan lidah.', 'Kesulitan menyusu pada bayi.'], 'gejala_klinis': ['Frenulum lingualis pendek dengan keterbatasan mobilitas lidah.', 'Lidah tidak dapat menyentuh langit-langit sehingga mengganggu bicara, menelan, menyusu, dan kebersihan mulut.'], 'patofisiologi': 'Anomali perkembangan masa fusi lidah prenatal dan faktor genetik terkait X-linked cleft palate syndrome (mutasi gen TBX22).', 'kriteria_diagnosis': ['Frenulum normal: >16 mm (buku tertulis 16 mm).', 'Klas 1 (Mild): 12-16 mm.', 'Klas 2 (Moderate): 8-11 mm.', 'Klas 3 (Severe): 3-7 mm.', 'Klas 4 (Complete): <3 mm.'], 'diagnosis_banding': ['Mikroglosia'], 'pemeriksaan_penunjang': ['Tidak memerlukan pemeriksaan penunjang.'], 'rekomendasi': 'Terapi wicara jika perlu. Frenektomi jika mengganggu pola makan, berbicara, dan menyusu.', 'kie': ['Edukasi orang tua/anak bahwa bukan kondisi berbahaya dan tidak menular.', 'Instruksi menjaga oral hygiene.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Baik jika tidak terdapat komplikasi pembedahan.', 'daftar_pustaka_ppk': ['Scully C, Flint SR, Bagan JV, Porter SR, Moos KF. 2010. Oral and Maxillofacial Disease 4th edn. Informa UK.', 'Ghom AG. 2002. Textbook of Oral Medicine 2nd edn. Jaypee Brothers Medical Publisher.', 'Messner AH, et al. 2000. Arch Otolaryngol Head Neck Surg, 126(1): 36-39.', 'Saeid M, et al. 2009. Familial Ankyloglossia (Tongue-tie): A Case Report. Acta Medica Iranica, 48(2).', "Sadler TW. 2012. Langman's Medical Embryology 12th Ed."], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'aphthous like ulcer': {'no_ppk': 6, 'kode_ppk': '0006/PPK IPM/1/2020', 'halaman_buku': '17-19', 'nama_klinis': 'Aphthous Like Ulcer', 'sinonim': ['Ulser mirip aftosa'], 'icd_10': 'K12.1 Other forms of stomatitis', 'icd_9': ['89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity', '86.28 Nonexcisional debridement of wound, infection or burn', '96.54 Dental scaling, polishing, and debridement'], 'kategori': 'Lesi Ulserasi', 'urgensi': 'Sedang', 'ikon': '⭕', 'deskripsi': 'Ulser kambuhan di rongga mulut yang dilatarbelakangi oleh penyakit sistemik.', 'anamnesis_ppk': ['Sariawan berulang pada usia 25-50 tahun.', 'Memiliki kelainan sistemik atau riwayat kelainan sistemik.'], 'gejala_klinis': ['Ulser tepi membulat atau ireguler, dengan/tanpa peninggian margin.', 'Tidak terdapat indurasi, sakit, batas jelas, warna putih kekuningan hingga kemerahan.'], 'patofisiologi': 'Diawali nyeri 24-48 jam dengan makula kemerahan, lalu papula putih yang berulserasi dan membesar dalam 48-72 jam (episode ±2 minggu). Disebabkan disfungsi innate immune primer terkait mutasi protein modulator inflamasi dan apoptosis.', 'kriteria_diagnosis': ['Ulser rekuren dengan latar penyakit sistemik: IBD (Crohn/ulcerative colitis) & Celiac, Behcet, HIV (major aphthae), cyclic neutropenia, anemia (Fe/folat/B12), leukemia, autoimun (SLE), hipertiroid, gagal ginjal kronis, reaksi hipersensitivitas, atau oral GvHD.'], 'diagnosis_banding': ['Stomatitis aftosa rekuren (SAR)'], 'pemeriksaan_penunjang': ['Darah lengkap, endoskopi, tes autoimun (sesuai penyakit sistemik yang mendasari).'], 'rekomendasi': 'Konsultasi/rawat bersama Spesialis Penyakit Dalam. Antiinflamasi: kortikosteroid topikal/oral, topical hyaluronic acid. Antiseptik topikal: chlorhexidine gluconate 0,12%, benzydamine HCl, chlorine dioxide, PVP-I, essential oil.', 'kie': ['Mengendalikan penyakit sistemik penyerta.', 'Menjaga kebersihan rongga mulut.', 'Menjaga pola makan dan stres.'], 'prognosis': 'Sedang, tergantung dari kondisi sistemik.', 'keberhasilan_perawatan': 'Perbaikan klinis, penurunan rekurensi, penyakit sistemik terkontrol.', 'daftar_pustaka_ppk': ["Glick M. 2015. Burket's Oral Medicine, 12th Ed. Philadelphia: People Medical Publishing.", 'Langlais PR, Miller SC, Gehrig JS. 2013. Atlas Berwarna Lesi Mulut Yang Sering Ditemukan (4th ed.). Jakarta: EGC.', 'Laskaris G. 2013. Color Atlas of Oral Diseases in Children and Adolescents.', 'Scully C. 2013. Oral and Maxillofacial Medicine, 3rd ed. Edinburgh: Elsevier.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'atypical facial pain': {'no_ppk': 7, 'kode_ppk': '0007/PPK IPM/1/2020', 'halaman_buku': '21-23', 'nama_klinis': 'Atypical Facial Pain / Atypical Odontalgia', 'sinonim': ['Atypical odontalgia'], 'icd_10': 'G50.1 Atypical facial pain', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation'], 'kategori': 'Nyeri Orofasial & Saraf', 'urgensi': 'Sedang', 'ikon': '⚡', 'deskripsi': 'Menurut International Headache Society, nyeri di daerah fasial yang tidak memenuhi kriteria lain setelah menyingkirkan penyebab organik. Atypical odontalgia adalah nyeri/hipersensitif gigi tanpa penyebab yang teridentifikasi.', 'anamnesis_ppk': ['1-2% populasi; perempuan > laki-laki (70%), usia 30-50 tahun.', 'Nyeri terutama rahang atas, tidak mengikuti distribusi saraf trigeminal, sering melewati midline/bilateral.', 'Nyeri tumpul, dalam, berulang, terbakar, kronis sepanjang hari namun tidak membangunkan saat tidur.', 'Sering disertai mulut kering, gangguan pengecapan, sakit kepala, kecemasan/depresi, riwayat multipel perawatan tanpa perbaikan.'], 'gejala_klinis': ['Tidak ditemukan eritema, pembengkakan, atau penyebab odontogenik/lokal nyata.', 'Tidak ada tanda neurologikal objektif; radiologi dan darah dalam batas normal.'], 'patofisiologi': 'Belum pasti; diduga peningkatan aktivitas serebral terhadap stimulus perifer yang memicu pelepasan neuropeptida, radikal bebas, dan prostaglandin. Predisposisi: stres berlebih, cancerphobia, hipokondriasis, depresi, psikosis.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis tanpa ditemukan kelainan klinis saat pemeriksaan fisik.'], 'diagnosis_banding': ['Trigeminal neuralgia', 'Post Herpetic Neuralgia'], 'pemeriksaan_penunjang': ['CT Scan', 'MRI', 'Panoramik'], 'rekomendasi': 'Farmakologi: antidepresan/modulasi nyeri (amitriptyline, dosulepin, doxepin, fluoxetine, clonazepam, gabapentin, nortriptyline, trazodone). Non-farmakologi: konsultasi Spesialis Saraf/Psikiatri.', 'kie': ['Menjelaskan penyakit dan diagnosis.', 'Menjelaskan faktor pemicu dan faktor yang memperberat keluhan.', 'Edukasi mengenai oral hygiene.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Keluhan subjektif (nyeri) berkurang/terkendali.', 'daftar_pustaka_ppk': ['Scully. 2008. Oral Maxillofacial Medicine, 2nd ed. Elsevier, London, pp. 159-162.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'bells palsy': {'no_ppk': 8, 'kode_ppk': '0008/PPK IPM/1/2020', 'halaman_buku': '25-27', 'nama_klinis': "Bell's Palsy", 'sinonim': ['Paralisis nervus fasialis perifer'], 'icd_10': "G51.0 Bell's Palsy", 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination'], 'kategori': 'Nyeri Orofasial & Saraf', 'urgensi': 'Tinggi (Rujuk Cepat)', 'ikon': '🧠', 'deskripsi': 'Paralisis akut saraf motorik bawah (palsy) pada wajah akibat kelumpuhan akut nervus fasialis perifer yang tidak diketahui penyebabnya (unilateral atau bilateral).', 'anamnesis_ppk': ['Perubahan mulut saat bangun tidur, gosok gigi, berkumur, minum, atau berbicara.', 'Asimetri wajah dan gangguan menutup mata sempurna.', 'Dapat disertai nyeri sekitar telinga/rahang 24-48 jam sebelum kelumpuhan akut (puncak maksimal 48 jam).', 'Gangguan pengecapan/pendengaran, mati rasa wajah/lidah, mata dan mulut kering.'], 'gejala_klinis': ['Paralisis unilateral wajah bagian atas dan bawah.', "Bell's phenomenon (bola mata berputar ke atas saat menutup mata).", 'Tidak dapat bersiul/meniup; air keluar dari sisi mulut lumpuh saat minum/berkumur.', 'Hilangnya pengecapan 2/3 anterior lidah dan salivasi pada sisi paralisis.'], 'patofisiologi': 'Prevalensi 1:10.000, dewasa muda, idiopatik (demyelinisasi di kanal stylomastoid). Terkait riwayat infeksi HSV, kehamilan, hipertensi, DM, multipel sklerosis, limfoma, atau kelainan granulomatosa.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis.', "Riwayat dan gejala nyeri khas Bell's palsy.", 'Memenuhi kriteria pemeriksaan fisik.'], 'diagnosis_banding': ['Stroke', 'Sindroma Guillain-Barre', 'Basilar meningitis', 'Cerebellar pontine angle tumor'], 'pemeriksaan_penunjang': ['Uji fungsi pengecap 2/3 anterior lidah (sederhana atau elektrogustometri).'], 'rekomendasi': 'Rujuk ke Spesialis Saraf, Spesialis Mata, dan Fisioterapi (bersamaan prednison: massage otot wajah 5 menit pagi dan sore atau faradisasi).', 'kie': ['Informasi kondisi penyakit dan rujukan.', 'Pemantauan oral hygiene dan diet lunak TKTP.', 'Risiko infeksi sekunder karena mulut tidak menutup sempurna.', 'Kemungkinan jumlah saliva berlebih.'], 'prognosis': 'Sepertiga sembuh sempurna tanpa sisa, sepertiga sembuh dengan gejala sisa fungsi otot.', 'keberhasilan_perawatan': 'Bentuk wajah kembali normal/tidak perot.', 'daftar_pustaka_ppk': ["Bahrudin M. 2011. Bell's palsy. Ejournal UMM, Vol. 7, No. 15.", 'Scully C. 2010. Oral Medicine and Pathology at a Glance, 1st ed. Iowa: Wiley Blackwell.', 'Taylor DC. 2018. Bell Palsy. Medscape.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'burning mouth syndrome': {'no_ppk': 9, 'kode_ppk': '0009/PPK IPM/1/2020', 'halaman_buku': '29-30', 'nama_klinis': 'Burning Mouth Syndrome (Sindrom Mulut Terbakar)', 'sinonim': ['BMS', 'Sindrom mulut terbakar', 'Glossodynia'], 'icd_10': 'K14.6 Glossodynia', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '96.54 Dental scaling, polishing, and debridement'], 'kategori': 'Nyeri Orofasial & Saraf', 'urgensi': 'Rendah-Sedang', 'ikon': '🔥', 'deskripsi': 'Rasa nyeri di rongga mulut seperti terbakar tanpa disertai manifestasi klinis. Dibagi menjadi Primary/Idiopathic BMS dan Secondary BMS (faktor lokal/sistemik).', 'anamnesis_ppk': ['Rasa nyeri seperti terbakar biasanya di 2/3 anterior lidah.', 'Sering melibatkan lebih dari satu area (palatum durum, bibir, atau gingiva).'], 'gejala_klinis': ['Secara objektif tidak ditemukan kelainan klinis.'], 'patofisiologi': 'Tipe 1: tidak ada gejala pagi hari, berkurang malam hari. Tipe 2: nyeri sepanjang hari hingga sulit tidur. Tipe 3: nyeri intermiten.', 'kriteria_diagnosis': ['Pemeriksaan subjektif tanpa gambaran klinis, dirasakan bilateral, sering pada tipe 2.'], 'diagnosis_banding': ['Diabetes melitus', 'Anemia defisiensi Asam Folat, Fe, B12, Zinc', 'Perubahan hormonal', 'Kandidiasis oral', 'Lichen planus', 'Efek samping obat (antihipertensi, antikonvulsi)', 'Depresi / cancerphobia'], 'pemeriksaan_penunjang': ['Pemeriksaan hematologi.', 'Pemeriksaan serologi.', 'Kuesioner indikator Depresi Anxiety Stress.'], 'rekomendasi': 'Simtomatis dan rujuk ke spesialis terkait.', 'kie': ['Edukasi pemakaian obat dan faktor lokal (kandidiasis, lichen planus, alergi).', 'Edukasi faktor sistemik (hormonal, defisiensi folat/Fe/B12, DM, efek obat, autoimun).', 'Menjelaskan etiologi dan faktor predisposisi.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Berkurangnya keluhan subjektif.', 'daftar_pustaka_ppk': ["Glick M. 2015. Burket's Oral Medicine, 12th ed. Philadelphia (USA).", 'Ghom AG. 2010. Textbook of Oral Medicine, 2nd ed. New Delhi.', 'Scully. 2013. Oral & Maxillofacial Medicine, 3rd ed. Elsevier Ltd, London.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'cancerphobia': {'no_ppk': 10, 'kode_ppk': '0010/PPK IPM/1/2020', 'halaman_buku': '31-32', 'nama_klinis': 'Cancerphobia', 'sinonim': ['Fobia kanker mulut'], 'icd_10': 'F40.298 Other specified phobia', 'icd_9': ['89.0 Diagnostic interview, consultation, and evaluation'], 'kategori': 'Psikosomatis & Varian Normal', 'urgensi': 'Rendah', 'ikon': '💭', 'deskripsi': 'Kondisi patologis/non-patologis dalam mulut yang dikhawatirkan pasien sebagai suatu keganasan/kanker mulut.', 'anamnesis_ppk': ['Cemas/khawatir/ketakutan berlebihan terhadap kondisi lokal rongga mulut yang baru disadari.', 'Riwayat paparan informasi mengenai keganasan.'], 'gejala_klinis': ["Anatomi normal, variasi normal (torus palatinus, Fordyce's granule), atau ulser aftosa jinak yang bukan merupakan keganasan."], 'patofisiologi': 'Psikologis, psikosomatis.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis.', 'Memenuhi kriteria pemeriksaan klinis.'], 'diagnosis_banding': ['Berbagai lesi penyakit mulut'], 'pemeriksaan_penunjang': ['Pemeriksaan histopatologi (bila diperlukan).'], 'rekomendasi': 'Penjelasan/reassurance kepada pasien; rujuk ke psikolog/psikiater bila diperlukan.', 'kie': ['Menjelaskan kondisi yang dicemaskan adalah normal/variasi normal/patologis jinak dan bukan keganasan.'], 'prognosis': 'Baik bila pasien memahami dan menerima penjelasan dokter.', 'keberhasilan_perawatan': 'Rasa cemas pasien berkurang/hilang.', 'daftar_pustaka_ppk': ["Glick M. 2015. Burket's Oral Medicine (12th Edition). Philadelphia (USA).", 'Scully. 2013. Oral & Maxillofacial Medicine (3rd Edition). London: Elsevier Ltd.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'exfoliative cheilitis': {'no_ppk': 11, 'kode_ppk': '0011/PPK IPM/1/2020', 'halaman_buku': '33-35', 'nama_klinis': 'Cheilitis / Exfoliative Cheilitis', 'sinonim': ['Common cheilitis', 'Cheilitis sicca', 'Dehydration cheilitis', 'Chapped lips', 'Cheilitis simplex', 'Factitious cheilitis', 'Le tic de lèvres'], 'icd_10': 'K13.0 Diseases of Lips', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity', '93.57 Application of Other Wound Dressing'], 'kategori': 'OPMD & Lesi Bibir', 'urgensi': 'Rendah', 'ikon': '\U0001fae6', 'deskripsi': 'Peradangan superfisial kronis pada merah bibir yang ditandai deskuamasi persisten dengan skuama kecoklatan.', 'anamnesis_ppk': ['Rasa sakit, terbakar, dan luka pada bibir yang hilang timbul tanpa demam.'], 'gejala_klinis': ['Deskuamasi pada bibir, fisura, dapat dikelilingi eritema hingga krusta kuning, coklat, atau kemerahan.'], 'patofisiologi': 'Dehidrasi, angin/suhu dingin, iritasi mekanis (menjilat/menggigit bibir / cheilophagia terkait stres/kompulsif), efek samping retinoid sistemik, atau eksim atopi.', 'kriteria_diagnosis': ['Deskuamasi/eksfoliasi, fisura, ulserasi, eritema pada bibir.'], 'diagnosis_banding': ['Actinic cheilitis', 'Glandular cheilitis'], 'pemeriksaan_penunjang': ['Biopsi/histopatologi hanya jika terdapat kecurigaan keganasan.'], 'rekomendasi': 'Eliminasi etiologi/psikoterapi bila perlu. Steroid topikal jangka pendek (hidrokortison), kombinasi hidrokortison + iodoquinol untuk kasus kronis, petrolatum gel, asam salisilat, krim antibakteri/antijamur, serta multivitamin.', 'kie': ['Meningkatkan kebersihan rongga mulut.', 'Menghentikan kebiasaan buruk menjilat bibir.', 'Pola makan seimbang.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Perbaikan klinis dan psikologis.', 'daftar_pustaka_ppk': ['Aydin E, et al. 2008. Factitious cheilitis: a case report. J Med Case Reports, 2(29): 1-4.', "Field A, Longman L. 2003. Tyldesley's Oral Medicine, 5th ed.", 'Ghom AG. 2010. Textbook of Oral Medicine, 2nd ed., pp. 567-568.', "Glick M, Ship JA. 2015. Burket's Oral Medicine, 12th ed.", 'Lindenmüller IH, Itin PH, Fistarol SK. 2014. Quintessence Int., 10: 875-883.', 'Scully C, et al. 2010. Oral and Maxillofacial Diseases, 4th ed., pp. 95, 199-200.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'cheilitis glandularis': {'no_ppk': 12, 'kode_ppk': '0012/PPK IPM/1/2020', 'halaman_buku': '37-39', 'nama_klinis': 'Cheilitis Glandularis', 'sinonim': ["Baelz's disease (tipe superfisial supuratif)", 'Myxadenitis labialis'], 'icd_10': 'K.13.0 Diseases of lips', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '96.54 Dental scaling, polishing, and debridement'], 'kategori': 'OPMD & Lesi Bibir', 'urgensi': 'Sedang', 'ikon': '💧', 'deskripsi': 'Kondisi idiopatik jarang berupa peradangan kelenjar saliva minor, khususnya pada bibir bawah.', 'anamnesis_ppk': ['Bibir bengkak (umumnya bibir bawah), lengket, menebal, koreng mudah terlepas tapi terbentuk kembali.', 'Dapat nyeri dan bernanah (supuratif); umumnya riwayat paparan sinar matahari kronis.'], 'gejala_klinis': ['Tahap awal: edema simetris, everted, padat, makula eritema multipel.', 'Tahap menengah: plak/krusta kekuningan mudah diseka, bibir berkilau dan lengket.', 'Tahap lanjut: atrofi, kering, berfisur, bersisik, hilangnya vermillion border, nyeri; tipe supuratif disertai fistula/supurasi.'], 'patofisiologi': 'Etiologi tidak pasti (sinar matahari kronis, tembakau, sifilis, kebersihan buruk, herediter). 18%-35% kasus dapat berlanjut menjadi actinic cheilitis dan karsinoma sel skuamosa. Inflamasi dan dilatasi duktus saliva minor menyebabkan sekresi mukopurulen yang mengering menjadi krusta.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis.', 'Memenuhi kriteria pemeriksaan klinis.'], 'diagnosis_banding': ['Exfoliative cheilitis', 'Cheilitis granulomatosa', 'Contact cheilitis', 'Actinic cheilitis'], 'pemeriksaan_penunjang': ['Tidak diperlukan.'], 'rekomendasi': 'Topikal tabir surya atau emollient. Bila edema menetap/alasan estetik, rujuk ke Spesialis Bedah Mulut.', 'kie': ['Edukasi penyakit, faktor predisposisi, rencana perawatan & efek samping.', 'Edukasi gizi, pola makan, gaya hidup sehat, dan kebersihan rongga mulut.'], 'prognosis': 'Baik sampai sedang jika segera dirawat; edema menetap memerlukan tindakan invasif.', 'keberhasilan_perawatan': 'Lesi secara klinis hilang.', 'daftar_pustaka_ppk': ['Neville BW, et al. 2009. Oral & Maxillofacial Pathology, 2nd ed., p. 397.', 'Langlais RP, Miller CS. 2003. Color Atlas of Common Oral Disease, 2nd ed., pp. 66-67.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'cheilosis': {'no_ppk': 13, 'kode_ppk': '0013/PPK IPM/1/2020', 'halaman_buku': '41-42', 'nama_klinis': 'Cheilosis', 'sinonim': ['Bibir pecah-pecah non-inflamasi'], 'icd_10': 'K13.0 Diseases of lips', 'icd_9': ['89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'kategori': 'OPMD & Lesi Bibir', 'urgensi': 'Rendah', 'ikon': '🌵', 'deskripsi': 'Kondisi non-inflamasi pada bibir yang ditandai bibir pecah-pecah dan berfisur.', 'anamnesis_ppk': ['Bibir mengelupas tanpa diikuti peradangan dan gangguan sistemik.'], 'gejala_klinis': ['Bibir deskuamasi, kering, berfisur dengan atau tanpa area kemerahan.'], 'patofisiologi': 'Paparan angin dingin/panas menyebabkan hilangnya elastisitas mukosa bibir sehingga kering dan mengelupas.', 'kriteria_diagnosis': ['Bibir mengelupas dan berfisur tanpa peradangan.'], 'diagnosis_banding': ['Exfoliative cheilitis', 'Actinic cheilitis'], 'pemeriksaan_penunjang': ['Tidak diperlukan pemeriksaan.'], 'rekomendasi': 'Eliminasi faktor predisposisi (kurang minum, kebiasaan menjilat bibir). Non-farmakologis: pelembab bibir dan instruksi rehidrasi.', 'kie': ['Perbanyak minum air putih serta konsumsi buah dan sayur.', 'Tingkatkan oral hygiene dan hentikan kebiasaan buruk.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Perbaikan klinis dan kebiasaan buruk hilang.', 'daftar_pustaka_ppk': ['Evert A. 2013. Riboflavin, UF Health.', 'Laskaris G. 2013. Color Atlas of Oral Diseases in Children and Adolescents.', "Rajendran & Sivapathasundharam. 2012. Shafer's Textbook of Oral Pathology, 7th ed.", 'Scully C. 2010. Oral Medicine & Pathology at a Glance, 1st ed.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'chemical burn': {'no_ppk': 14, 'kode_ppk': '0014/PPK IPM/1/2020', 'halaman_buku': '43-45', 'nama_klinis': 'Chemical Burn (Luka Bakar Kimiawi)', 'sinonim': ['Luka bakar kimia mukosa mulut'], 'icd_10': 'T28.5 Corrosion of mouth and pharynx', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'kategori': 'Kebiasaan & Trauma', 'urgensi': 'Sedang', 'ikon': '⚗️', 'deskripsi': 'Lesi erosi atau ulserasi disertai pseudomembran (jaringan nekrotik) akibat paparan bahan kimia pada mukosa rongga mulut.', 'anamnesis_ppk': ['Nyeri akibat luka di rongga mulut setelah penggunaan bahan kimia topikal oleh pasien atau tindakan klinis.'], 'gejala_klinis': ['Erosi, eritema, edema superfisial, ulserasi hingga nekrosis.', 'Lesi awal putih, kasar/keriput yang dapat dikelupas meninggalkan dasar merah (sloughing).', 'Kontak singkat sembuh tanpa parut dalam 10-15 hari.'], 'patofisiologi': 'Agen asam atau basa menyebabkan koagulasi protein sel epitel, memisahkan epitel dari jaringan bawahnya dan meningkatkan respon inflamasi.', 'kriteria_diagnosis': ['Riwayat kontak bahan kimia yang berdekatan waktu timbulnya lesi.', 'Ulserasi dan nekrosis mukosa tepat pada area kontak bahan kimia.'], 'diagnosis_banding': ['Kandidiasis pseudomembran akut / Oral thrush', 'Infeksi virus Herpes Simpleks'], 'pemeriksaan_penunjang': ['Tidak perlu jika etiologi jelas dan sembuh 10-15 hari.', 'Kultur bakteri jika tidak sembuh dalam 2 minggu.', 'Radiografi periapikal jika dicurigai kebocoran bahan pengisi saluran akar.'], 'rekomendasi': 'Hentikan agen kimia penyebab, debridemen jaringan nekrotik, tingkatkan OH, diet lunak tidak pedas. Farmakologis: anestetikum/analgesik topikal, antiinflamasi steroid/non-steroid topikal, antibiotik jika nekrosis luas dan tidak sembuh dalam 2 minggu.', 'kie': ['Jelaskan kondisi tidak berbahaya/tidak menular dan hentikan penyebab.', 'Jaga oral hygiene dan gunakan obat topikal sesuai instruksi.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Perbaikan klinis, nyeri hilang, sembuh sempurna dalam 10-14 hari.', 'daftar_pustaka_ppk': ['Bruch JM, Treister NS. 2010. Clinical of Oral Medicine and Pathology, p. 47.', "Cawson RA, Odell EW. 2002. Cawson's Essential of Oral Pathology and Oral Medicine, 7th ed.", 'Dilsiz A. 2010. J Clin Exp Dent, 2(1): 51-54.', 'Eversole LR. 2011. Clinical Outline of Oral Pathology, 4th ed.', "Glick M, Ship JA. 2015. Burket's Oral Medicine, 12th ed.", 'Gilvetti C, et al. 2010. Br Dent J, 208(7): 297-300.', 'Scully C, et al. 2010. Oral Medicine and Pathology at a Glance.', 'Scully C. 2013. Oral & Maxillofacial Medicine, 3rd ed.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'coated tongue': {'no_ppk': 15, 'kode_ppk': '0015/PPK IPM/1/2020', 'halaman_buku': '47-50', 'nama_klinis': 'Coated Tongue', 'sinonim': ['Lidah berselaput'], 'icd_10': 'K14.3', 'icd_9': ['89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity', '96.54 Dental scaling, polishing, and debridement'], 'kategori': 'Kebersihan Mulut', 'urgensi': 'Rendah', 'ikon': '👅', 'deskripsi': 'Lapisan putih-kecoklatan pada dorsum lidah yang terdiri dari akumulasi deskuamasi sel epitel, sel darah, metabolit, nutrien dan bakteri, tidak disertai pemanjangan papila filiformis dan dapat menyebabkan bau mulut.', 'anamnesis_ppk': ['Lidah tampak kotor dengan lapisan tebal putih, kuning, atau kecoklatan.', 'Keluhan gangguan pengecapan dan bau mulut (halitosis).', 'Evaluasi mobilitas lidah, aliran saliva, diet lunak, dehidrasi, obat kumur pengoksidasi/antibiotik, dan oral hygiene.'], 'gejala_klinis': ['Lapisan bervariasi tipis seperti susu hingga tebal kotor kecoklatan pada dorsum lidah terutama posterior.', 'Dapat dikerok (pseudomembran), tidak meninggalkan dasar eritematus, asimtomatik, batas tidak jelas, tanpa peninggian.', 'Skor warna PPK: 0=pink, 1=putih, 2=kuning/coklat terang, 3=coklat, 4=hitam. TCI = (Total skor 0-18 / 18) x 100%.'], 'patofisiologi': 'Idiopatik dengan predisposisi berkurangnya mobilitas lidah, aliran saliva menurun, diet lunak kurang abrasif, antibiotik/agen pengoksidasi, dehidrasi, OH buruk, demam, dan penyakit sistemik sehingga keseimbangan produksi dan deskuamasi keratin terganggu.', 'kriteria_diagnosis': ['Pseudomembran putih kecoklatan yang dapat dikerok, tidak meninggalkan dasar eritematus, dan tidak sakit.'], 'diagnosis_banding': ['Hypertrophy of tongue papillae', 'Pseudomembranous candidiasis', 'Hairy tongue'], 'pemeriksaan_penunjang': ['Tidak diperlukan pemeriksaan penunjang.'], 'rekomendasi': 'Observasi, eliminasi faktor predisposisi, tingkatkan oral hygiene dan pola makan gizi seimbang. Pembersihan mekanis rutin menggunakan sikat gigi atau tongue scraper.', 'kie': ['Pembersihan lidah dengan sikat gigi atau tongue scraper.', 'Mengonsumsi banyak air putih.', 'Mengonsumsi sayur atau buah-buahan berserat.', 'Menghentikan kebiasaan merokok/alkohol.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Lidah tampak bersih.', 'daftar_pustaka_ppk': ['AAOMP. 2005. Coated tongue.', "Field AE, Longman L, Tyldesleys WR. 2003. Tyldesley's Oral Medicine. 5th Ed. Oxford University Press.", "Greenberg & Glick. 2015. Burket's Oral Medicine. 12th Ed. London.", 'Gómez SM, et al. 2001. Journal of Clinical Periodontology, 28(10): 970-978.', 'Shimizu T, et al. 2007. Journal of Oral Rehabilitation, (34): 442-447.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'crenated tongue': {'no_ppk': 16, 'kode_ppk': '0016/PPK IPM/1/2020', 'halaman_buku': '51-52', 'nama_klinis': 'Crenated Tongue (Scalloped Tongue)', 'sinonim': ['Scalloped tongue', 'Lingua indentata', 'Pie crust tongue', 'Crenulated tongue'], 'icd_10': 'K14.8 Other diseases of tongue', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'kategori': 'Varian Anatomis & Kongenital', 'urgensi': 'Rendah', 'ikon': '〰️', 'deskripsi': 'Bentuk lidah yang memiliki indentasi akibat kompresi pada gigi-geligi di sekitarnya.', 'anamnesis_ppk': ['Tepi lidah tampak berlekuk-lekuk atau bergelombang tanpa keluhan sakit.'], 'gejala_klinis': ['Lidah bergelombang mengikuti kontur gigi tanpa nyeri atau gangguan fungsi.'], 'patofisiologi': 'Kondisi fisiologis/normal akibat kombinasi ukuran lidah, kelengkapan gigi, dan tekanan lidah. Dapat menyertai makroglosia sistemik (hipotiroid, sarkoidosis, amiloidosis, anemia, DM) atau OSA.', 'kriteria_diagnosis': ['Tepi lidah bergelombang mengikuti permukaan gigi-geligi.'], 'diagnosis_banding': ['Fissured tongue', 'Bifid tongue', 'Ankyloglossia'], 'pemeriksaan_penunjang': ['Tidak diperlukan pemeriksaan penunjang.'], 'rekomendasi': 'Eliminasi faktor predisposisi; tidak diperlukan tatalaksana khusus. Jaga OH dan pola hidup sehat.', 'kie': ['Penjelasan bahwa kondisi merupakan varian normal, tidak menular, dan tidak berbahaya.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Tidak ada keluhan.', 'daftar_pustaka_ppk': ['Ghom A, Ghom S. 2014. Textbook of Oral Medicine, 3rd ed., p. 514.', 'Mattoo KA. 2017. Tongue crenation (scalloped tongue) case report. JMSCR, 5(9): 28201-28203.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'eritroplakia': {'no_ppk': 17, 'kode_ppk': '0017/PPK IPM/1/2020', 'halaman_buku': '53-55', 'nama_klinis': 'Eritroplakia', 'sinonim': ['Erythroplakia'], 'icd_10': 'K13.29 Other disturbance of oral epithelium, including tongue', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', 'V72.62 Laboratory examination'], 'kategori': 'OPMD & Keganasan', 'urgensi': 'Tinggi (OPMD)', 'ikon': '🔴', 'deskripsi': 'Patch berwarna merah terang yang secara klinis dan patologis tidak dapat dikategorikan sebagai lesi lain.', 'anamnesis_ppk': ['Umumnya ditemukan tidak disengaja dan asimtomatis.', 'Lebih sering pada laki-laki, puncak prevalensi usia 65-74 tahun.', 'Riwayat merokok, alkohol, atau mengunyah pinang/tembakau.'], 'gejala_klinis': ['Ekstraoral: tidak ada kelainan.', 'Intraoral: makula ireguler merah terang, batas jelas, datar/sedikit cekung, soliter, diameter 1-1,5 cm (kadang s.d. 4 cm), halus seperti beludru, tanpa indurasi kecuali sudah karsinoma in situ.', 'Dua tipe: homogen (mukosa bukal/palatum molle) dan non-homogen/eritroleukoplakia (lateral lidah/pipi/palatum molle).'], 'patofisiologi': 'Berkaitan dengan riwayat merokok, konsumsi alkohol, serta mengunyah pinang/tembakau.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis, pemeriksaan klinis, dan pemeriksaan penunjang.'], 'diagnosis_banding': ['Kemerahan karena trauma fisik/khemis/bakteri/jamur', 'Oral lichen planus tipe erosif atau atrofik', 'Median rhomboid glossitis', 'Benign migratory glossitis'], 'pemeriksaan_penunjang': ['Pemeriksaan histopatologi'], 'rekomendasi': 'Eliminasi faktor predisposisi. Bila HPA menunjukkan displasia atau karsinoma in situ lakukan eksisi lokal. Terapi suportif antioksidan. Rujuk ke bagian onkologi jika sudah terjadi keganasan.', 'kie': ['Penjelasan penyakit dan faktor predisposisi.', 'Hentikan merokok, mengunyah tembakau, dan alkohol.', 'Kontrol periodik observasi klinis pada bulan ke-1, 3, 6, dan 12.'], 'prognosis': 'Baik jika hasil HPA menunjukkan displasia ringan.', 'keberhasilan_perawatan': 'Perbaikan lesi klinis dan eliminasi etiologi/faktor predisposisi.', 'daftar_pustaka_ppk': ['DeLong L & Burkhart NW. 2008. General and Oral Pathology for the Dental Hygienist.', 'Kahn MA & Hall JM. 2014. The ADA Practical Guide to Soft Tissue Oral Disease.', 'Laskaris G. 2017. Color Atlas of Oral Diseases, 4th ed.', 'Langlais RP, Craig SM, Nield-Gehrig JS. 2009. Color Atlas Common Oral Diseases, 4th ed.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'erythema multiforme': {'no_ppk': 18, 'kode_ppk': '0018/PPK IPM/1/2020', 'halaman_buku': '57-59', 'nama_klinis': 'Erythema Multiforme', 'sinonim': ['EM minor', 'EM mayor'], 'icd_10': 'L51 Erythema Multiforme', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation'], 'kategori': 'Imunologi & Vesikulobulosa', 'urgensi': 'Tinggi', 'ikon': '🎯', 'deskripsi': 'Peradangan akut pada mukosa mulut dan kulit yang menyebabkan lesi dengan bentuk bervariasi (multiform).', 'anamnesis_ppk': ['Luka pada mulut dan bibir disertai perdarahan yang bersifat akut.', 'Riwayat pemakaian obat-obatan baru.', 'Gejala prodromal: malaise, demam, mialgia, sakit tenggorokan.'], 'gejala_klinis': ['Intraoral: erosi/ulserasi ireguler mudah berdarah di mukosa labial, lingual, bukal, bilateral/simetris.', 'Ekstraoral bibir: erosi meluas, edema, perdarahan spontan, krusta merah kehitaman.', 'Kulit: lesi patognomonik berupa target lesion <3 cm dengan 3 zona konsentris; muncul 24 jam, penuh 72 jam, bertahan >=1 minggu.', 'Klasifikasi: EM minor (1 mukosa/kulit), EM mayor (>2 mukosa + kulit); spektrum berat melibatkan SJS/TEN.'], 'patofisiologi': 'Reaksi imun dimediasi sel / deposisi kompleks imun pada kerentanan genetik. Predisposisi: reaktivasi HSV (HAEM) serta alergi obat/makanan/bahan lain.', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis, pemeriksaan fisik, dan pemeriksaan penunjang.'], 'diagnosis_banding': ['Herpes labialis (bibir)', 'Pemphigus vulgaris', 'Mucous membrane pemphigoid', 'Early Stevens-Johnson Syndrome (SJS)', 'Drug-induced stomatitis kontak alergika'], 'pemeriksaan_penunjang': ['Tidak diperlukan bila klinis jelas.', 'DPL, titer antibodi anti HSV-1/HSV-2, Mycoplasma pneumoniae.', 'Prick/patch test kutan untuk identifikasi obat penyebab.'], 'rekomendasi': 'Farmakologis: steroid topikal/sistemik sesuai keparahan, simtomatis (antipiretik/analgesik), suportif multivitamin, kausatif asiklovir jika akibat reaktivasi HSV. Non-farmakologis: diet lunak TKTP nutrisi seimbang.', 'kie': ['Penjelasan penyakit, pemicu, dan faktor memperberat.', 'Eliminasi etiologi, diet lunak TKTP, hidrasi, istirahat cukup, hindari stres.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Berkurangnya keluhan subjektif, perbaikan klinis, penyebab terkendali.', 'daftar_pustaka_ppk': ["Glick M. 2015. Burket's Oral Medicine (12th Ed.).", 'Scully. 2013. Oral & Maxillofacial Medicine (3rd Ed.). London: Elsevier Ltd.', 'Regezi, Sciubba, Jordan. 2017. Oral Pathology (7th Ed.). London: Elsevier Ltd.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'eksostosis': {'no_ppk': 19, 'kode_ppk': '0019/PPK IPM/1/2020', 'halaman_buku': '61-62', 'nama_klinis': 'Eksostosis', 'sinonim': ['Oral exostosis'], 'icd_10': 'M27.8 Other specified diseases of jaws', 'icd_9': ['89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'kategori': 'Varian Anatomis', 'urgensi': 'Rendah', 'ikon': '🦴', 'deskripsi': 'Pertumbuhan jinak jaringan tulang yang menonjol keluar dari permukaan tulang, dapat timbul pada permukaan bukal/labial rahang atas dan bawah.', 'anamnesis_ppk': ['Benjolan dalam mulut yang menimbulkan kekhawatiran/tidak nyaman; kadang sakit jika teriritasi.'], 'gejala_klinis': ['Tonjolan tulang keras pada permukaan bukal/labial, ukuran dan bentuk bervariasi, ditutupi mukosa normal, umumnya asimtomatik.'], 'patofisiologi': 'Diduga faktor genetika dan lingkungan seperti tekanan mastikasi.', 'kriteria_diagnosis': ['Pembengkakan tulang keras ditutupi mukosa normal.'], 'diagnosis_banding': ['Abses', 'Fibrous dysplasia', 'Osteoma'], 'pemeriksaan_penunjang': ['Tidak perlu; bila mencurigakan lakukan foto Rontgen/CT-scan.'], 'rekomendasi': 'Observasi bila tidak mengganggu. Bila iritasi/meradang: obat kumur klorheksidin glukonat 0,1%-0,2% atau kortikosteroid topikal (triamcinolone). Rujuk bedah mulut bila mengganggu pembuatan protesa.', 'kie': ['Menenangkan pasien bahwa bukan keganasan.', 'Pola hidup sehat dan waspada iritasi/peradangan.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Pasien mengerti kondisi merupakan varian normal.', 'daftar_pustaka_ppk': ['Regezi JA, Sciubba JJ, Jordan RCK. 2017. Oral Pathology, 7th Ed., p. 309.', 'Neville BW, et al. 2016. Oral and Maxillofacial Pathology, 4th Ed., pp. 19-20.', 'Hupp JR, Ellis E, Tucker MR. 2013. Contemporary Oral and Maxillofacial Surgery, 6th Ed., pp. 209-213.', 'Archer WH. 1975. Oral and Maxillofacial Surgery, 5th Ed.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'fibroma': {'no_ppk': 20, 'kode_ppk': '0020/PPK IPM/1/2020', 'halaman_buku': '63-64', 'nama_klinis': 'Fibroma', 'sinonim': ['Irritation fibroma'], 'icd_10': 'D10.30 Benign neoplasm of unspecified part of mouth', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination'], 'kategori': 'Kebiasaan & Trauma', 'urgensi': 'Rendah', 'ikon': '⚪', 'deskripsi': 'Tumor jinak akibat reaksi hiperplastik jaringan ikat fibrosa terhadap iritasi lokal atau trauma dengan pertumbuhan lambat.', 'anamnesis_ppk': ['Benjolan tidak sakit di area mudah tergigit (bibir bawah, lateral lidah, mukosa bukal).', 'Riwayat trauma atau iritasi lokal.'], 'gejala_klinis': ['Nodul permukaan halus, firm-sessile atau pedunculated, warna merah muda sama dengan mukosa sekitar.', 'Ukuran 1-20 mm; trauma berulang dapat menyebabkan hiperkeratosis atau ulserasi. Umumnya asimtomatik.'], 'patofisiologi': 'Trauma gigitan pada mukosa pipi/bibir atau penggunaan gigi tiruan yang mengiritasi.', 'kriteria_diagnosis': ['Nodul halus firm-sessile/pedunculated sewarna mukosa sekitar, ukuran 1-20 mm, asimtomatik.'], 'diagnosis_banding': ['Lipoma', 'Mucocele', 'Papilloma', 'Granuloma piogenik'], 'pemeriksaan_penunjang': ['Umumnya tidak perlu; pemeriksaan histopatologi bila diperlukan.'], 'rekomendasi': 'Konsultasi/rujuk ke Sp.BMM, perbaikan gigi tiruan, dan perbaikan oklusi (occlusal adjustment).', 'kie': ['Penjelasan penyakit dan penanganan.', 'Mengganti gigi tiruan dan perbaikan gigitan/kebiasaan mengunyah seimbang.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Hilangnya gambaran klinis.', 'daftar_pustaka_ppk': ["Glick M. 2015. Burket's Oral Medicine, 12th Ed.", "Robinson, et al. 2018. Soames' and Southam's Oral Pathology, 5th Ed."], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'fissured tongue': {'no_ppk': 21, 'kode_ppk': '0021/PPK IPM/1/2020', 'halaman_buku': '65-67', 'nama_klinis': 'Fissured Tongue', 'sinonim': ['Scrotal tongue', 'Lingua plicata', 'Plicated tongue', 'Furrowed tongue', 'Grooved tongue'], 'icd_10': 'K14.5 Plicated tongue', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'kategori': 'Varian Anatomis & Kongenital', 'urgensi': 'Rendah', 'ikon': '🧩', 'deskripsi': 'Kondisi lidah dengan fisura, alur, atau celah memanjang pada dorsum lidah tanpa menembus otot lidah.', 'anamnesis_ppk': ['Celah pada dorsum lidah tampak seperti terbelah, biasanya tidak sakit.', 'Kadang terasa sakit/terbakar setelah iritasi; sering bersifat herediter.'], 'gejala_klinis': ['Fisura/celah sempit atau meluas di dorsum lidah dengan arah dan kedalaman bervariasi.', 'Sering ditemukan bersamaan dengan geographic tongue.'], 'patofisiologi': 'Anomali perkembangan terkait polimorfisme gen/autosomal dominan herediter; dapat berkembang bertambah banyak/dalam seiring usia.', 'kriteria_diagnosis': ['Lesi jelas berupa fisura/celah pada dorsum lidah.'], 'diagnosis_banding': ["Melkerson-Rosenthal syndrome (trias: fissured tongue, granulomatous cheilitis, Bell's palsy)", 'Fissured tongue terkait Sjögren Syndrome'], 'pemeriksaan_penunjang': ['Tidak perlu pemeriksaan penunjang.'], 'rekomendasi': 'Observasi. Bila sakit: antiinflamasi topikal non-steroid gel/obat kumur. Bila OH buruk/coated tongue: kumur klorheksidin glukonat 0,2% 2x10 ml/hari (maks. 14 hari).', 'kie': ['Edukasi bahwa variasi normal, tidak ganas, tidak berbahaya, tidak menular.', 'Hentikan kebiasaan buruk, hindari makanan terlalu panas/pedas/tajam, sikat lidah dan jaga OH.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Tidak ada perubahan progresif dan tidak sakit.', 'daftar_pustaka_ppk': ['Bhat Z, et al. 2018. IADS, 4(3): 133-135.', 'Bruch JM, Treister NS. 2010. Clinical of Oral Medicine and Pathology, p. 20.', 'Gandolfo S, Scully C, Carrozzo M. 2006. Oral Medicine, 2nd ed., pp. 75-77.', "Jontell M, Holmstrup P. 2008. Burket's Oral Medicine, 11th ed., p. 104.", 'Kamakshi J, et al. 2018. J Dent Sci, 3(6): 000189.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'fixed food eruption': {'no_ppk': 22, 'kode_ppk': '0022/PPK IPM/1/2020', 'halaman_buku': '69-71', 'nama_klinis': 'Fixed Food Eruption (FFE)', 'sinonim': ['Reaksi alergi makanan menetap'], 'icd_10': 'K12.1 Other form of stomatitis', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation'], 'kategori': 'Imunologi & Hipersensitivitas', 'urgensi': 'Sedang', 'ikon': '🍽️', 'deskripsi': 'Reaksi hipersensitivitas mukosa akibat bahan makanan tertentu yang berulang timbul pada tempat yang sama.', 'anamnesis_ppk': ['Riwayat konsumsi makanan/minuman pemicu.', 'Prodromal gatal, sensitif, terbakar pada bibir/perbatasan kulit diikuti lepuhan mudah pecah; nyeri 2 hari pertama.'], 'gejala_klinis': ['Lesi selalu muncul berulang di lokasi sama (bibir, tangan, kaki, paha) meninggalkan hiperpigmentasi.', 'Disertai gejala sistemik: demam, artralgia, dan limfadenopati.'], 'patofisiologi': 'Hipersensitivitas tipe I (IgE/sel mast pada tangan/wajah) dan tipe IVc (sel T CD8+ memori, ekspresi TNF-alfa, ICAM-1, dan IFN-gamma pada mukosa mulut).', 'kriteria_diagnosis': ['Memenuhi kriteria anamnesis, pemeriksaan klinis, dan pemeriksaan penunjang.'], 'diagnosis_banding': ['Fixed drug eruption', 'Stomatitis venenata', 'Stomatitis medikamentosa', 'Erythema multiforme'], 'pemeriksaan_penunjang': ['Pemeriksaan alergi (skin test, prick test, patch test).', 'Pemeriksaan serologi IgE.'], 'rekomendasi': 'Catat makanan/minuman harian dan lokasi kekambuhan. Pemberian antihistamin dan kortikosteroid oral/topikal bila perlu.', 'kie': ['Edukasi penyakit, faktor predisposisi, rencana perawatan & efek samping.', 'Edukasi gizi, pola makan, gaya hidup sehat, dan kebersihan rongga mulut.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Lesi secara klinis hilang.', 'daftar_pustaka_ppk': ['Baratawidjaja KG, Rengganis I. 2012. Imunologi Dasar, Ed. ke-10, FKUI, pp. 369-389.', 'Delong L, Burkhart NW. 2008. General and Oral Pathology, pp. 309-311, 328-330.', "Greenberg. 2008. Burket's Oral Medicine, 11th Ed.", 'Langlais RP. 1994. Color Atlas of Common Oral Diseases, 2nd ed., pp. 2-4, 140.', 'Akib AA, Munasir Z, Kurniati N. 2010. Buku Ajar Alergi-Imunologi Anak, Ed. ke-2, IDAI.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'fordyces spots': {'no_ppk': 23, 'kode_ppk': '0023/PPK IPM/1/2020', 'halaman_buku': '73-75', 'nama_klinis': "Fordyce's Spots / Granules", 'sinonim': ["Fordyce's granules", 'Milk spot'], 'icd_10': 'Q38.6 Other congenital malformations of mouth', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination'], 'kategori': 'Varian Anatomis', 'urgensi': 'Rendah', 'ikon': '🟡', 'deskripsi': 'Kelainan perkembangan berupa kumpulan kelenjar sebasea heterotopik pada rongga mulut yang tertutup mukosa (umumnya di submukosa).', 'anamnesis_ppk': ['Lebih sering pada laki-laki dewasa, bilateral simetris di mukosa bukal area molar, bibir dalam, atau retromolar.'], 'gejala_klinis': ['Titik putih kekuningan (milk spot), tidak sakit, pucat, terpisah atau berkelompok membentuk plak sedikit menonjol.', 'Umumnya tanpa gejala (kadang terasa kasar).'], 'patofisiologi': 'Inklusi jaringan ektoderm kulit ke rongga mulut saat perkembangan maksila/mandibula embrional; kelenjar sebasea tanpa folikel rambut, sangat jarang mengalami perubahan patologis.', 'kriteria_diagnosis': ['Titik putih kekuningan (milk spot), tidak sakit.'], 'diagnosis_banding': ['Milia', 'Sebaceous hyperplasia'], 'pemeriksaan_penunjang': ['Tidak diperlukan (jinak/variasi normal).'], 'rekomendasi': 'Observasi. Bila alasan kosmetik: rujukan micro-punch surgery, electrodessication, laser CO2, isotretinoin oral, asam trikloroasetat/bikloroasetat topikal, 5-ALA, PDT, atau chemical cauterization.', 'kie': ['Edukasi penyakit/variasi normal, pemicu, dan oral hygiene.'], 'prognosis': 'Baik', 'keberhasilan_perawatan': 'Pasien menyadari bahwa lesi merupakan varian normal.', 'daftar_pustaka_ppk': ['Gaballah KY, Rahimi I. 2014. Dent Res J (Isfahan), 11: 553-558.', 'Ghom AG. 2010. Textbook of Oral Medicine, 2nd ed., pp. 173-174.', 'Matto KA, Singh M, Gupt S. 2014. Oral Surgery, Oral Medicine, Oral Radiology, 2(2): 23-24.', 'Mutizwa MM, Berk DR. 2014. Pediatr Dermatol, 31: 73-75.', 'Mansur AT, Aydingoz IE. 2012. Acta Derm Venereol, 92: 177-178.'], 'status_ekstraksi': 'Lengkap', 'sumber_tipe': 'PPK IPM 2020'}, 'geographic tongue': {'no_ppk': 24, 'kode_ppk': '0024/PPK IPM/1/2020', 'halaman_buku': '77 (lanjutan hal. 78-80 belum terekstrak)', 'nama_klinis': 'Geographic Tongue', 'sinonim': ['Erythema migrans', 'Stomatitis migrans', 'Benign migratory glossitis'], 'icd_10': 'Belum terekstrak (lihat hal. 78-80)', 'icd_9': ['Belum terekstrak (lihat hal. 78-80)'], 'kategori': 'Varian Anatomis & Lesi Lidah', 'urgensi': 'Rendah', 'ikon': '🗺️', 'deskripsi': 'Lesi jinak pada lidah/mukosa mulut dengan bercak merah bertepi putih meninggi menyerupai pulau dan letaknya berpindah-pindah.', 'anamnesis_ppk': ['Asimtomatis atau terasa tidak nyaman, panas, gatal/perih pada lidah dan hilang timbul.', 'Sering memicu kekhawatiran estetika atau cancerphobia.'], 'gejala_klinis': ['Bercak merah akibat atrofi (depapilasi) papila filiformis dengan tepi putih meninggi seperti pulau yang berpindah-pindah.', 'Dapat muncul bersamaan dengan fissured tongue.'], 'patofisiologi': 'Parakeratosis, akantosis, inflamasi subepitelial oleh limfosit T, dan migrasi granulosit transepitel. Pemicu diperkirakan terkait stres, defisiensi nutrisi, herediter, psoriasis, hormonal, atopi/reaksi... [lanjutan teks terpotong pada file PDF].', 'kriteria_diagnosis': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'diagnosis_banding': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'pemeriksaan_penunjang': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'rekomendasi': 'Belum terekstrak — unggah halaman 77-80 PDF untuk melengkapi tatalaksana & kode ICD.', 'kie': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'prognosis': 'Belum terekstrak.', 'keberhasilan_perawatan': 'Belum terekstrak.', 'daftar_pustaka_ppk': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'status_ekstraksi': 'Sebagian (hal. 77 saja)', 'sumber_tipe': 'PPK IPM 2020'}}

PPK_TOC_INDEX: list[tuple[int, str, int]] = [(1, 'ACTINIC CHEILITIS', 1), (2, 'ANGINA BULOSA HEMORHAGIK', 5), (3, 'ANGIONEUROTIC EDEMA', 7), (4, 'ANGULAR CHEILITIS', 11), (5, 'ANKYLOGLOSSIA', 15), (6, 'APHTHOUS LIKE ULCER', 17), (7, 'ATYPICAL FACIAL PAIN', 21), (8, "BELL'S PALSY", 25), (9, 'BURNING MOUTH SYNDROME', 29), (10, 'CANCERPHOBIA', 31), (11, 'CHEILITIS / EXFOLIATIVE CHEILITIS', 33), (12, 'CHEILITIS GLANDULARIS', 37), (13, 'CHEILOSIS', 41), (14, 'CHEMICAL BURN', 43), (15, 'COATED TONGUE', 47), (16, 'CRENATED TONGUE', 51), (17, 'ERITROPLAKIA', 53), (18, 'ERYTHEMA MULTIFORME', 57), (19, 'EKSOSTOSIS', 61), (20, 'FIBROMA', 63), (21, 'FISSURED TONGUE', 65), (22, 'FIXED FOOD ERUPTION', 69), (23, "FORDYCE'S SPOTS", 73), (24, 'GEOGRAPHIC TONGUE', 77), (25, 'GINGIVAL ENLARGEMENT', 81), (26, 'GLOSSITIS TERKAIT KELAINAN SISTEMIK', 89), (27, 'GLOSSOPHARYNGEAL NEURALGIA', 91), (28, 'HAEMANGIOMA ORAL', 95), (29, 'HAIRY TONGUE', 97), (30, 'HALITOSIS', 101), (31, 'HAND, FOOT, AND MOUTH DISEASE', 105), (32, 'HEMIFASIAL HIPERTROFI', 109), (33, 'HERPANGINA', 113), (34, 'HERPES LABIALIS REKUREN', 115), (35, 'HERPES ZOSTER', 117), (36, 'INFEKSI VIRUS HERPES SIMPLEKS (HSV 1 DAN 2)', 121), (37, 'KANDIDIASIS ATROFIK KRONIK', 125), (38, 'KANDIDIASIS ERITEMATUS AKUT', 129), (39, 'KANDIDIASIS HIPERPLASIA KRONIK', 133), (40, 'KANDIDIASIS OROFARING', 137), (41, 'KANDIDIASIS PSEUDOMEMBRAN AKUT', 141), (42, 'KARSINOMA MUKOEPIDERMOID', 145), (43, 'KARSINOMA SEL SKUAMOSA ORAL', 149), (44, 'KISTA KELENJAR LIUR', 153), (45, 'LEUKOPLAKIA', 155), (46, 'LICHENOID CONTACT REACTION ORAL', 159), (47, 'LICHEN PLANUS ORAL', 163), (48, 'LIMFANGIOMA ORAL', 169), (49, 'LINEAR GINGIVAL ERYTHEMA', 173), (50, 'MAKROGLOSIA', 175), (51, 'MAKULA MELANOTIK', 177), (52, 'MANIFESTASI ORAL DARI ACTINOMYCOSIS', 179), (53, 'MANIFESTASI ORAL DARI AMILOIDOSIS', 183), (54, 'MANIFESTASI ORAL DARI COCCIDIOIDOMYCOSIS', 187), (55, 'MANIFESTASI ORAL DARI CONDYLOMA ACUMINATA', 191), (56, 'MANIFESTASI ORAL DARI CRYPTOCOCCUS NEOFORMANS', 193), (57, 'MANIFESTASI ORAL DARI DERMATITIS HERPETIFORMIS', 197), (58, 'MANIFESTASI ORAL DARI EPIDERMOLISIS BULOSA', 201), (59, 'MANIFESTASI ORAL DARI GONORRHEA', 203), (60, 'MANIFESTASI ORAL DARI GRAFT VERSUS HOST DISEASE', 207), (61, 'MANIFESTASI ORAL DARI HISTOPLASMOSIS', 211), (62, 'MANIFESTASI ORAL DARI IMMUNE THROMBOCYTOPENIC PURPURA', 215), (63, 'MANIFESTASI ORAL DARI LEUKEMIA', 219), (64, 'MANIFESTASI ORAL DARI LUPUS ERITEMATOUS (DISKOID DAN SISTEMIK)', 223), (65, 'MANIFESTASI ORAL DARI MONONUKLEOSIS', 227), (66, 'MANIFESTASI ORAL DARI MORBUS HANSEN', 231), (67, 'MANIFESTASI ORAL DARI MUCORMYCOSIS', 237), (68, 'MANIFESTASI ORAL DARI NERVUS INTERMEDIUS NEURALGIA', 241), (69, 'MANIFESTASI ORAL DARI PARANEOPLASTIC PEMPHIGUS', 245), (70, 'MANIFESTASI ORAL DARI MONONUKLEOSIS [tercetak duplikat di Daftar Isi asli hal. ix]', 249), (71, 'MANIFESTASI ORAL DARI PENYAKIT ADDISON', 253), (72, 'MANIFESTASI ORAL DARI PENYAKIT CELIAC', 257), (73, 'MANIFESTASI ORAL DARI PENYAKIT CROHN', 261), (74, 'MANIFESTASI ORAL DARI PENYAKIT LINEAR IgA', 267), (75, 'MANIFESTASI ORAL DARI POST HERPETIC NEURALGIA', 271), (76, 'MANIFESTASI ORAL DARI REFERRED PAIN', 275), (77, 'MANIFESTASI ORAL DARI SARCOIDOSIS', 279), (78, 'MANIFESTASI ORAL DARI SIFILIS', 285), (79, 'MANIFESTASI ORAL DARI SINDROMA BEHCET', 291), (80, 'MANIFESTASI ORAL DARI SINDROMA PEUTZ-JEGHERS', 295), (81, 'MANIFESTASI ORAL DARI SINDROMA PFAPA', 297), (82, 'MANIFESTASI ORAL DARI SINDROMA SJOGREN', 299), (83, 'MANIFESTASI ORAL DARI SINDROMA STEVEN-JOHNSON', 307), (84, 'MANIFESTASI ORAL DARI TUBERKULOSIS', 313), (85, 'MANIFESTASI ORAL DARI WEGENER GRANULOMATOSIS', 317), (86, 'MEDIAN RHOMBOID GLOSSITIS', 321), (87, 'MELANOMA MALIGNA ORAL', 325), (88, 'MIKROGLOSIA', 329), (89, 'CHEEK BITING / MORSICATIO BUCCARUM', 331), (90, 'MUCOUS MEMBRANE PEMPHIGOID', 335), (91, 'MUKOSITIS TERKAIT RADIOTERAPI/KEMOTERAPI', 339), (92, 'NECROTIZING SIALOMETAPLASIA', 343), (93, 'NECROTIZING ULCERATIVE STOMATITIS', 347), (94, 'ORAL HAIRY LEUKOPLAKIA', 351), (95, 'OROFACIAL GRANULOMATOSIS', 355), (96, 'OSTEORADIONEKROSIS ORAL', 359), (97, 'PAPILOMA TERKAIT INFEKSI HPV (ORAL WARTS)', 363), (98, 'PAROTITIS / MUMPS', 365), (99, 'PIGMENTASI FISIOLOGIS', 369), (100, 'PIGMENTASI ORAL TERKAIT LOGAM BERAT', 373), (101, 'PIGMENTASI ORAL TERKAIT OBAT-OBATAN', 377), (102, 'PYOSTOMATITIS VEGETANS', 381), (103, 'SARKOMA KAPOSI ORAL', 385), (104, 'SIALADENITIS BAKTERIAL', 389), (105, 'SIALOLITHIASIS', 393), (106, 'SIALORRHEA / PTYALISM', 397), (107, "SMOKER'S MELANOSIS", 401), (108, 'STOMATITIS AFTOSA REKUREN', 403), (109, 'STOMATITIS KONTAK / FIXED DRUG ERUPTION', 409), (110, 'STOMATITIS MEDIKAMENTOSA', 417), (111, 'STOMATITIS NIKOTINA', 421), (112, 'STOMATITIS UREMIK', 423), (113, 'SUBMUKOSIS FIBROSIS', 427), (114, 'AMALGAM TATTOO', 431), (115, 'TEMPOROMANDIBULAR JOINT DISORDER', 435), (116, 'THERMAL BURN', 439), (117, 'TORUS MANDIBULARIS', 441), (118, 'TORUS PALATINUS', 445), (119, 'MANIFESTASI ORAL DARI TRIGEMINAL NEURALGIA', 449), (120, 'ULKUS TRAUMATIKUS KRONIK / ULKUS EOSINOFILIK', 453), (121, 'SUBLINGUAL VARICES / LINGUAL VARICOSITIES', 457), (122, 'WHITE SPONGE NEVUS', 461), (123, 'XEROSTOMIA / HIPOSALIVASI / HIPOPTYALISM', 465)]

ACTIVE_CLASSES: list[str] = ['BHT', 'ColdS', 'Geo-tongue', 'HZ', 'MRG', 'Major-SA', 'NicS', 'OCA', 'OHL', 'OLP', 'OPMD', 'Scall-tongue', 'Stom-Aph', 'Candidiasis', 'Fissured', 'Pharyngitis', 'Healthy-bucal', 'Healthy-labial', 'Healthy-palate', 'Healthy-pharyng', 'Healthy-tongue', 'Healthy-ventral', 'Others']

CLASSIFICATION_REGISTRY: dict[str, dict[str, Any]] = {'BHT': {'nama_klinis': 'Black Hairy Tongue (Lingua villosa nigra)', 'awam': 'Kondisi jinak akibat hipertrofi dan pemanjangan papila filiformis lidah yang disertai perubahan warna menjadi kehitaman ...', 'urgensi': 'Rendah', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Kondisi jinak akibat hipertrofi dan pemanjangan papila filiformis lidah yang disertai perubahan warna menjadi kehitaman atau kecokelatan.', 'etiologi': 'Kondisi jinak akibat hipertrofi dan pemanjangan papila filiformis lidah yang disertai perubahan warna menjadi kehitaman atau kecokelatan.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Oral hairy leukoplakia, pigmentasi ekstrinsik akibat obat/makanan, kandidiasis.', 'red_flag': 'Tidak membaik setelah pembersihan lidah rutin atau disertai lesi indurasi/ulseratif.', 'icd_10': 'K14.3', 'icd_9': [], 'no_ppk': 29, 'kode_ppk': 'Lihat PPK IPM 2020 No. 29', 'halaman_buku': '97', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'ColdS': {'nama_klinis': 'Cold Sore (Herpes labialis)', 'awam': 'Luka lepuh kecil yang nyeri di sekitar bibir akibat infeksi virus Herpes simplex (HSV-1).', 'urgensi': 'Sedang', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Luka lepuh kecil yang nyeri di sekitar bibir akibat infeksi virus Herpes simplex (HSV-1).', 'etiologi': 'Luka lepuh kecil yang nyeri di sekitar bibir akibat infeksi virus Herpes simplex (HSV-1).', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Impetigo, herpes zoster, stomatitis aftosa rekuren, angular cheilitis.', 'red_flag': 'Lesi menyebar luas, keterlibatan mata, demam tinggi, atau pasien imunokompromais.', 'icd_10': 'B00.1', 'icd_9': [], 'no_ppk': 34, 'kode_ppk': '0034/PPK IPM/1/2020', 'halaman_buku': '115-116', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'Geo-tongue': {'nama_klinis': 'Geographic Tongue (Benign migratory glossitis / Erythema migrans)', 'awam': 'Peradangan jinak pada lidah berupa bercak merah halus (depapilasi) dengan tepi putih yang bentuknya menyerupai pulau pad...', 'urgensi': 'Rendah', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Peradangan jinak pada lidah berupa bercak merah halus (depapilasi) dengan tepi putih yang bentuknya menyerupai pulau pada peta dan dapat berpindah-pindah.', 'etiologi': 'Parakeratosis, akantosis, inflamasi subepitelial oleh limfosit T, dan migrasi granulosit transepitel. Pemicu diperkirakan terkait stres, defisiensi nutrisi, herediter, psoriasis, hormonal, atopi/reaksi... [lanjutan teks terpotong pada file PDF].', 'tatalaksana': 'Belum terekstrak — unggah halaman 77-80 PDF untuk melengkapi tatalaksana & kode ICD.', 'banding': 'Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).', 'red_flag': 'Bercak merah menetap di lokasi yang sama >2 minggu tanpa berpindah atau disertai indurasi.', 'icd_10': 'Belum terekstrak (lihat hal. 78-80)', 'icd_9': ['Belum terekstrak (lihat hal. 78-80)'], 'no_ppk': 24, 'kode_ppk': '0024/PPK IPM/1/2020', 'halaman_buku': '77-79', 'anamnesis_ppk': ['Asimtomatis atau terasa tidak nyaman, panas, gatal/perih pada lidah dan hilang timbul.', 'Sering memicu kekhawatiran estetika atau cancerphobia.'], 'kie': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'prognosis': 'Belum terekstrak.', 'daftar_pustaka_ppk': ['Belum terekstrak (lihat PPK IPM 2020 hal. 78-80).'], 'sumber_tipe': 'PPK IPM 2020 (Lengkap) + Daftar Istilah Medis DOCX'}, 'HZ': {'nama_klinis': 'Herpes Zoster', 'awam': 'Infeksi virus Varicella-zoster (reaktivasi cacar air) yang dapat memunculkan ruam lepuh unilateral pada area saraf trige...', 'urgensi': 'Tinggi', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Infeksi virus Varicella-zoster (reaktivasi cacar air) yang dapat memunculkan ruam lepuh unilateral pada area saraf trigeminal di wajah atau rongga mulut.', 'etiologi': 'Infeksi virus Varicella-zoster (reaktivasi cacar air) yang dapat memunculkan ruam lepuh unilateral pada area saraf trigeminal di wajah atau rongga mulut.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Herpes simpleks, neuralgia trigeminal, stomatitis aftosa, impetigo.', 'red_flag': 'Keterlibatan cabang oftalmikus (n. V1 / ujung hidung), nyeri hebat, atau pasien imunokompromais — rujuk segera.', 'icd_10': 'B02.9', 'icd_9': [], 'no_ppk': 35, 'kode_ppk': '0035/PPK IPM/1/2020', 'halaman_buku': '117-119', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'MRG': {'nama_klinis': 'Median Rhomboid Glossitis', 'awam': 'Bercak kemerahan berbentuk belah ketupat atau oval yang licin (atrofi papila) tepat di bagian tengah punggung lidah, ser...', 'urgensi': 'Rendah', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Bercak kemerahan berbentuk belah ketupat atau oval yang licin (atrofi papila) tepat di bagian tengah punggung lidah, sering dikaitkan dengan infeksi jamur Candida kronis.', 'etiologi': 'Bercak kemerahan berbentuk belah ketupat atau oval yang licin (atrofi papila) tepat di bagian tengah punggung lidah, sering dikaitkan dengan infeksi jamur Candida kronis.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Geographic tongue, kandidiasis atrofik kronis, karsinoma sel skuamosa.', 'red_flag': 'Permukaan nodular/keras, ulserasi, atau tidak membaik pasca terapi antijamur bila ada kissing lesion.', 'icd_10': 'K14.2', 'icd_9': [], 'no_ppk': 86, 'kode_ppk': 'Lihat PPK IPM 2020 No. 86', 'halaman_buku': '321', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'Major-SA': {'nama_klinis': "Major Stomatitis Aphthosa (Recurrent aphthous stomatitis major / Sutton's disease)", 'awam': 'Sariawan berukuran besar (diameter >1 cm), dalam, sangat nyeri, membutuhkan waktu berminggu-minggu untuk sembuh, dan ser...', 'urgensi': 'Sedang–Tinggi', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Sariawan berukuran besar (diameter >1 cm), dalam, sangat nyeri, membutuhkan waktu berminggu-minggu untuk sembuh, dan sering meninggalkan jaringan parut.', 'etiologi': 'Sariawan berukuran besar (diameter >1 cm), dalam, sangat nyeri, membutuhkan waktu berminggu-minggu untuk sembuh, dan sering meninggalkan jaringan parut.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Karsinoma sel skuamosa oral, ulkus tuberkulosis, ulkus traumatikus kronis, penyakit Behcet.', 'red_flag': 'Ulkus soliter >1 cm yang tidak sembuh >3–4 minggu, tepi indurasi, atau limfadenopati servikal.', 'icd_10': 'K12.0', 'icd_9': [], 'no_ppk': 108, 'kode_ppk': 'Lihat PPK IPM 2020 No. 108', 'halaman_buku': '403', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'NicS': {'nama_klinis': "Nicotine Stomatitis (Stomatitis nicotina palati / Smoker's palate)", 'awam': 'Penebalan mukosa langit-langit mulut menjadi putih keabuan dengan bintik-bintik merah di tengahnya akibat paparan panas ...', 'urgensi': 'Sedang', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Penebalan mukosa langit-langit mulut menjadi putih keabuan dengan bintik-bintik merah di tengahnya akibat paparan panas kronis dari asap rokok/tembakau.', 'etiologi': 'Penebalan mukosa langit-langit mulut menjadi putih keabuan dengan bintik-bintik merah di tengahnya akibat paparan panas kronis dari asap rokok/tembakau.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': "Leukoplakia palatal, kandidiasis kronis, reverse smoker's palate (OPMD).", 'red_flag': 'Riwayat merokok terbalik (reverse smoking) atau area penebalan nodular/eritroplakia.', 'icd_10': 'K13.2', 'icd_9': [], 'no_ppk': 111, 'kode_ppk': 'Lihat PPK IPM 2020 No. 111', 'halaman_buku': '421', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'OCA': {'nama_klinis': 'Oral Cancer (Oral Squamous Cell Carcinoma)', 'awam': 'Kanker ganas pada rongga mulut (merujuk pada kanker oral karena kandidiasis sudah tercantum terpisah dalam daftar).', 'urgensi': 'Tinggi', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Kanker ganas pada rongga mulut (merujuk pada kanker oral karena kandidiasis sudah tercantum terpisah dalam daftar).', 'etiologi': 'Kanker ganas pada rongga mulut (merujuk pada kanker oral karena kandidiasis sudah tercantum terpisah dalam daftar).', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Ulkus traumatikus kronis, granuloma piogenik, tuberkulosis oral, leukoplakia verukosa.', 'red_flag': 'TANDA BAHAYA UTAMA: Lesi/ulkus indurasi tidak sembuh >2 minggu, perdarahan spontan, mobilitas gigi tanpa sebab, atau benjolan leher — rujuk segera ke Sp.BM/Bedah Onkologi untuk biopsi.', 'icd_10': 'C06', 'icd_9': [], 'no_ppk': 43, 'kode_ppk': '0043/PPK IPM/1/2020', 'halaman_buku': '149-151', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'OHL': {'nama_klinis': 'Oral Hairy Leukoplakia', 'awam': 'Plak putih berlipat/berambut yang tidak dapat dikerok, biasanya muncul di tepi lateral lidah akibat infeksi virus Epstei...', 'urgensi': 'Sedang–Tinggi', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Plak putih berlipat/berambut yang tidak dapat dikerok, biasanya muncul di tepi lateral lidah akibat infeksi virus Epstein-Barr (sering ditemukan pada pasien dengan penurunan sistem imun).', 'etiologi': 'Plak putih berlipat/berambut yang tidak dapat dikerok, biasanya muncul di tepi lateral lidah akibat infeksi virus Epstein-Barr (sering ditemukan pada pasien dengan penurunan sistem imun).', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Leukoplakia homogen, kandidiasis pseudomembranosa, morsicatio linguarum, lichen planus.', 'red_flag': 'Curiga imunokompromais/HIV yang belum terdiagnosis — pertimbangkan skrining medis menyeluruh.', 'icd_10': 'K13.3', 'icd_9': [], 'no_ppk': 94, 'kode_ppk': 'Lihat PPK IPM 2020 No. 94', 'halaman_buku': '351', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'OLP': {'nama_klinis': 'Oral Lichen Planus', 'awam': 'Penyakit inflamasi autoimun kronis pada selaput lendir mulut yang sering tampak seperti jaring-jaring putih (Wickham str...', 'urgensi': 'Sedang–Tinggi', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Penyakit inflamasi autoimun kronis pada selaput lendir mulut yang sering tampak seperti jaring-jaring putih (Wickham striae), bercak kemerahan, atau luka erosif.', 'etiologi': 'Penyakit inflamasi autoimun kronis pada selaput lendir mulut yang sering tampak seperti jaring-jaring putih (Wickham striae), bercak kemerahan, atau luka erosif.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Leukoplakia, lupus eritematosus, reaksi likenoid obat/amalgam, pemfigoid mukosa.', 'red_flag': 'Tipe erosif/atrofik kronis (potensi transformasi ganas OPMD) — evaluasi berkala & pertimbangkan biopsi.', 'icd_10': 'L43.8', 'icd_9': [], 'no_ppk': 47, 'kode_ppk': 'Lihat PPK IPM 2020 No. 47', 'halaman_buku': '163', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'OPMD': {'nama_klinis': 'Oral Potentially Malignant Disorders', 'awam': 'Kelompok kelainan atau lesi pada mukosa mulut yang memiliki risiko lebih tinggi untuk berkembang menjadi kanker mulut (c...', 'urgensi': 'Tinggi', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Kelompok kelainan atau lesi pada mukosa mulut yang memiliki risiko lebih tinggi untuk berkembang menjadi kanker mulut (contohnya leukoplakia, eritroplakia, atau fibrosis submukosa oral).', 'etiologi': 'Berkaitan dengan riwayat merokok, konsumsi alkohol, serta mengunyah pinang/tembakau.', 'tatalaksana': 'Eliminasi faktor predisposisi. Bila HPA menunjukkan displasia atau karsinoma in situ lakukan eksisi lokal. Terapi suportif antioksidan. Rujuk ke bagian onkologi jika sudah terjadi keganasan.', 'banding': 'Kemerahan karena trauma fisik/khemis/bakteri/jamur; Oral lichen planus tipe erosif atau atrofik; Median rhomboid glossitis; Benign migratory glossitis', 'red_flag': 'Bercak merah/putih tidak dapat dikerok yang menetap >2 minggu — wajib rujuk untuk biopsi/evaluasi displasia.', 'icd_10': 'K13.29 Other disturbance of oral epithelium, including tongue', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', 'V72.62 Laboratory examination'], 'no_ppk': 17, 'kode_ppk': '0017/PPK IPM/1/2020 (lihat juga No. 1, 45, 113)', 'halaman_buku': '1-3, 53-55, 155, 427', 'anamnesis_ppk': ['Umumnya ditemukan tidak disengaja dan asimtomatis.', 'Lebih sering pada laki-laki, puncak prevalensi usia 65-74 tahun.', 'Riwayat merokok, alkohol, atau mengunyah pinang/tembakau.'], 'kie': ['Penjelasan penyakit dan faktor predisposisi.', 'Hentikan merokok, mengunyah tembakau, dan alkohol.', 'Kontrol periodik observasi klinis pada bulan ke-1, 3, 6, dan 12.'], 'prognosis': 'Baik jika hasil HPA menunjukkan displasia ringan.', 'daftar_pustaka_ppk': ['DeLong L & Burkhart NW. 2008. General and Oral Pathology for the Dental Hygienist.', 'Kahn MA & Hall JM. 2014. The ADA Practical Guide to Soft Tissue Oral Disease.', 'Laskaris G. 2017. Color Atlas of Oral Diseases, 4th ed.', 'Langlais RP, Craig SM, Nield-Gehrig JS. 2009. Color Atlas Common Oral Diseases, 4th ed.'], 'sumber_tipe': 'PPK IPM 2020 (Lengkap) + Daftar Istilah Medis DOCX'}, 'Scall-tongue': {'nama_klinis': 'Scalloped Tongue (Crenated tongue / Lingua indentata)', 'awam': 'Tepi samping lidah yang tampak bergelombang atau berlekuk-lekuk mengikuti cetakan gigi akibat tekanan lidah ke gigi (ser...', 'urgensi': 'Rendah', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Tepi samping lidah yang tampak bergelombang atau berlekuk-lekuk mengikuti cetakan gigi akibat tekanan lidah ke gigi (sering terjadi pada makroglosia atau kebiasaan tongue thrusting).', 'etiologi': 'Kondisi fisiologis/normal akibat kombinasi ukuran lidah, kelengkapan gigi, dan tekanan lidah. Dapat menyertai makroglosia sistemik (hipotiroid, sarkoidosis, amiloidosis, anemia, DM) atau OSA.', 'tatalaksana': 'Eliminasi faktor predisposisi; tidak diperlukan tatalaksana khusus. Jaga OH dan pola hidup sehat.', 'banding': 'Fissured tongue; Bifid tongue; Ankyloglossia', 'red_flag': 'Disertai pembengkakan lidah progresif cepat, gangguan bicara/menelan, atau tanda sistemik.', 'icd_10': 'K14.8 Other diseases of tongue', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'no_ppk': 16, 'kode_ppk': '0016/PPK IPM/1/2020', 'halaman_buku': '51-52', 'anamnesis_ppk': ['Tepi lidah tampak berlekuk-lekuk atau bergelombang tanpa keluhan sakit.'], 'kie': ['Penjelasan bahwa kondisi merupakan varian normal, tidak menular, dan tidak berbahaya.'], 'prognosis': 'Baik', 'daftar_pustaka_ppk': ['Ghom A, Ghom S. 2014. Textbook of Oral Medicine, 3rd ed., p. 514.', 'Mattoo KA. 2017. Tongue crenation (scalloped tongue) case report. JMSCR, 5(9): 28201-28203.'], 'sumber_tipe': 'PPK IPM 2020 (Lengkap) + Daftar Istilah Medis DOCX'}, 'Stom-Aph': {'nama_klinis': 'Stomatitis Aphthosa (Recurrent aphthous stomatitis / Canker sore)', 'awam': 'Sariawan berulang berupa ulkus dangkal berbentuk bulat/oval dengan dasar kekuningan dan tepi kemerahan.', 'urgensi': 'Sedang', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Sariawan berulang berupa ulkus dangkal berbentuk bulat/oval dengan dasar kekuningan dan tepi kemerahan.', 'etiologi': 'Sariawan berulang berupa ulkus dangkal berbentuk bulat/oval dengan dasar kekuningan dan tepi kemerahan.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Ulkus traumatikus, herpes intraoral rekuren, eritema multiforme.', 'red_flag': 'Sariawan sangat sering kambuh, multipel, tidak sembuh >2 minggu, atau disertai ulkus genital/mata.', 'icd_10': 'K12.0', 'icd_9': [], 'no_ppk': 108, 'kode_ppk': 'Lihat PPK IPM 2020 No. 108', 'halaman_buku': '403', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'Candidiasis': {'nama_klinis': 'Oral Candidiasis (Oral thrush)', 'awam': 'Infeksi jamur (umumnya Candida albicans) pada rongga mulut yang ditandai dengan plak putih seperti kepala susu yang dapa...', 'urgensi': 'Sedang', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Infeksi jamur (umumnya Candida albicans) pada rongga mulut yang ditandai dengan plak putih seperti kepala susu yang dapat dikerok dan meninggalkan dasar kemerahan.', 'etiologi': 'Infeksi jamur (umumnya Candida albicans) pada rongga mulut yang ditandai dengan plak putih seperti kepala susu yang dapat dikerok dan meninggalkan dasar kemerahan.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Coated tongue, leukoplakia, oral hairy leukoplakia, chemical burn.', 'red_flag': 'Meluas ke orofaring/disfagia, kambuh berulang tanpa faktor lokal (curiga DM/imunokompromais).', 'icd_10': 'B37.0', 'icd_9': [], 'no_ppk': 41, 'kode_ppk': '0041/PPK IPM/1/2020', 'halaman_buku': '141-143', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'Fissured': {'nama_klinis': 'Fissured Tongue (Lingua plicata / Scrotal tongue)', 'awam': 'Variasi normal berupa celah-celah atau alur retakan pada permukaan punggung lidah.', 'urgensi': 'Rendah', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Variasi normal berupa celah-celah atau alur retakan pada permukaan punggung lidah.', 'etiologi': 'Anomali perkembangan terkait polimorfisme gen/autosomal dominan herediter; dapat berkembang bertambah banyak/dalam seiring usia.', 'tatalaksana': 'Observasi. Bila sakit: antiinflamasi topikal non-steroid gel/obat kumur. Bila OH buruk/coated tongue: kumur klorheksidin glukonat 0,2% 2x10 ml/hari (maks. 14 hari).', 'banding': "Melkerson-Rosenthal syndrome (trias: fissured tongue, granulomatous cheilitis, Bell's palsy); Fissured tongue terkait Sjögren Syndrome", 'red_flag': 'Disertai paralisis fasial atau pembengkakan bibir kronis.', 'icd_10': 'K14.5 Plicated tongue', 'icd_9': ['89.0 Diagnostic Interview, Consultation, and Evaluation', '89.31 Dental Examination', '27.29 Other diagnostic procedures on oral cavity'], 'no_ppk': 21, 'kode_ppk': '0021/PPK IPM/1/2020', 'halaman_buku': '65-67', 'anamnesis_ppk': ['Celah pada dorsum lidah tampak seperti terbelah, biasanya tidak sakit.', 'Kadang terasa sakit/terbakar setelah iritasi; sering bersifat herediter.'], 'kie': ['Edukasi bahwa variasi normal, tidak ganas, tidak berbahaya, tidak menular.', 'Hentikan kebiasaan buruk, hindari makanan terlalu panas/pedas/tajam, sikat lidah dan jaga OH.'], 'prognosis': 'Baik', 'daftar_pustaka_ppk': ['Bhat Z, et al. 2018. IADS, 4(3): 133-135.', 'Bruch JM, Treister NS. 2010. Clinical of Oral Medicine and Pathology, p. 20.', 'Gandolfo S, Scully C, Carrozzo M. 2006. Oral Medicine, 2nd ed., pp. 75-77.', "Jontell M, Holmstrup P. 2008. Burket's Oral Medicine, 11th ed., p. 104.", 'Kamakshi J, et al. 2018. J Dent Sci, 3(6): 000189.'], 'sumber_tipe': 'PPK IPM 2020 (Lengkap) + Daftar Istilah Medis DOCX'}, 'Pharyngitis': {'nama_klinis': 'Pharyngitis', 'awam': 'Peradangan pada faring (tenggorokan bagian belakang) yang menyebabkan nyeri telan dan kemerahan pada dinding belakang mu...', 'urgensi': 'Sedang', 'kategori': 'Patologis / Lesi & Variasi Normal', 'deskripsi': 'Peradangan pada faring (tenggorokan bagian belakang) yang menyebabkan nyeri telan dan kemerahan pada dinding belakang mulut.', 'etiologi': 'Peradangan pada faring (tenggorokan bagian belakang) yang menyebabkan nyeri telan dan kemerahan pada dinding belakang mulut.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Tonsilitis, herpangina, mononukleosis infeksiosa, kandidiasis orofaring.', 'red_flag': 'Demam tinggi, kesulitan menelan berat/sesak napas, atau eksudat luas — rujuk dokter/THT.', 'icd_10': 'J02.9', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Referensi silang PPK No. 33 (Herpangina)', 'halaman_buku': '113', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Tergantung diagnosis definitif dan tata laksana.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}, 'Healthy-bucal': {'nama_klinis': 'Healthy Buccal Mucosa', 'awam': 'Mukosa pipi bagian dalam yang sehat.', 'urgensi': 'Rendah', 'kategori': 'Jaringan Sehat / Normal', 'deskripsi': 'Mukosa pipi bagian dalam yang sehat.', 'etiologi': 'Mukosa pipi bagian dalam yang sehat.', 'tatalaksana': 'Pertahankan kebersihan rongga mulut dan pemeriksaan rutin setiap 6 bulan.', 'banding': 'Lesi subklinis dini.', 'red_flag': 'Tetap periksa klinis bila pasien mengeluhkan nyeri atau benjolan yang tidak tampak di foto.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Daftar_Istilah_Medis_Rongga_Mulut.docx', 'halaman_buku': '-', 'anamnesis_ppk': ['Apakah ada keluhan nyeri, perih, rasa terbakar, atau benjolan yang tidak tampak pada foto?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'Daftar Istilah Medis DOCX (Normal)'}, 'Healthy-labial': {'nama_klinis': 'Healthy Labial Mucosa', 'awam': 'Mukosa bibir bagian dalam yang sehat.', 'urgensi': 'Rendah', 'kategori': 'Jaringan Sehat / Normal', 'deskripsi': 'Mukosa bibir bagian dalam yang sehat.', 'etiologi': 'Mukosa bibir bagian dalam yang sehat.', 'tatalaksana': 'Pertahankan kebersihan rongga mulut dan pemeriksaan rutin setiap 6 bulan.', 'banding': 'Lesi subklinis dini.', 'red_flag': 'Tetap periksa klinis bila pasien mengeluhkan nyeri atau benjolan yang tidak tampak di foto.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Daftar_Istilah_Medis_Rongga_Mulut.docx', 'halaman_buku': '-', 'anamnesis_ppk': ['Apakah ada keluhan nyeri, perih, rasa terbakar, atau benjolan yang tidak tampak pada foto?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'Daftar Istilah Medis DOCX (Normal)'}, 'Healthy-palate': {'nama_klinis': 'Healthy Palate', 'awam': 'Langit-langit mulut (palatum keras maupun lunak) yang sehat.', 'urgensi': 'Rendah', 'kategori': 'Jaringan Sehat / Normal', 'deskripsi': 'Langit-langit mulut (palatum keras maupun lunak) yang sehat.', 'etiologi': 'Langit-langit mulut (palatum keras maupun lunak) yang sehat.', 'tatalaksana': 'Pertahankan kebersihan rongga mulut dan pemeriksaan rutin setiap 6 bulan.', 'banding': 'Lesi subklinis dini.', 'red_flag': 'Tetap periksa klinis bila pasien mengeluhkan nyeri atau benjolan yang tidak tampak di foto.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Daftar_Istilah_Medis_Rongga_Mulut.docx', 'halaman_buku': '-', 'anamnesis_ppk': ['Apakah ada keluhan nyeri, perih, rasa terbakar, atau benjolan yang tidak tampak pada foto?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'Daftar Istilah Medis DOCX (Normal)'}, 'Healthy-pharyng': {'nama_klinis': 'Healthy Pharynx', 'awam': 'Dinding tenggorokan bagian belakang yang sehat.', 'urgensi': 'Rendah', 'kategori': 'Jaringan Sehat / Normal', 'deskripsi': 'Dinding tenggorokan bagian belakang yang sehat.', 'etiologi': 'Dinding tenggorokan bagian belakang yang sehat.', 'tatalaksana': 'Pertahankan kebersihan rongga mulut dan pemeriksaan rutin setiap 6 bulan.', 'banding': 'Lesi subklinis dini.', 'red_flag': 'Tetap periksa klinis bila pasien mengeluhkan nyeri telan atau rasa tidak nyaman di tenggorokan.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Daftar_Istilah_Medis_Rongga_Mulut.docx', 'halaman_buku': '-', 'anamnesis_ppk': ['Apakah ada keluhan nyeri, perih, rasa terbakar, atau benjolan yang tidak tampak pada foto?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'Daftar Istilah Medis DOCX (Normal)'}, 'Healthy-tongue': {'nama_klinis': 'Healthy Dorsal Tongue', 'awam': 'Permukaan bagian atas (punggung) lidah yang sehat.', 'urgensi': 'Rendah', 'kategori': 'Jaringan Sehat / Normal', 'deskripsi': 'Permukaan bagian atas (punggung) lidah yang sehat.', 'etiologi': 'Permukaan bagian atas (punggung) lidah yang sehat.', 'tatalaksana': 'Pertahankan kebersihan rongga mulut dan pemeriksaan rutin setiap 6 bulan.', 'banding': 'Lesi subklinis dini.', 'red_flag': 'Tetap periksa klinis bila ada rasa terbakar (burning mouth) atau gangguan pengecapan.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Daftar_Istilah_Medis_Rongga_Mulut.docx', 'halaman_buku': '-', 'anamnesis_ppk': ['Apakah ada keluhan nyeri, perih, rasa terbakar, atau benjolan yang tidak tampak pada foto?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'Daftar Istilah Medis DOCX (Normal)'}, 'Healthy-ventral': {'nama_klinis': 'Healthy Ventral Tongue', 'awam': 'Permukaan bagian bawah lidah yang sehat.', 'urgensi': 'Rendah', 'kategori': 'Jaringan Sehat / Normal', 'deskripsi': 'Permukaan bagian bawah lidah yang sehat.', 'etiologi': 'Permukaan bagian bawah lidah yang sehat.', 'tatalaksana': 'Pertahankan kebersihan rongga mulut dan pemeriksaan rutin setiap 6 bulan.', 'banding': 'Lesi subklinis dini.', 'red_flag': 'Area ventral lidah adalah lokasi risiko tinggi OSCC; lakukan palpasi langsung bila ada keluhan.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Daftar_Istilah_Medis_Rongga_Mulut.docx', 'halaman_buku': '-', 'anamnesis_ppk': ['Apakah ada keluhan nyeri, perih, rasa terbakar, atau benjolan yang tidak tampak pada foto?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'Daftar Istilah Medis DOCX (Normal)'}, 'Others': {'nama_klinis': 'Others', 'awam': 'Kategori untuk jenis lesi atau temuan rongga mulut lain yang tidak termasuk dalam daftar label spesifik di atas.', 'urgensi': 'Sedang', 'kategori': 'Lainnya', 'deskripsi': 'Kategori untuk jenis lesi atau temuan rongga mulut lain yang tidak termasuk dalam daftar label spesifik di atas.', 'etiologi': 'Kategori untuk jenis lesi atau temuan rongga mulut lain yang tidak termasuk dalam daftar label spesifik di atas.', 'tatalaksana': 'Lakukan evaluasi klinis langsung, edukasi kebersihan rongga mulut, dan rujuk ke dokter gigi spesialis penyakit mulut (Sp.PM) bila gejala menetap >2 minggu atau muncul tanda bahaya.', 'banding': 'Berbagai kelainan mukosa di luar 22 kelas spesifik model.', 'red_flag': 'Wajib pemeriksaan klinis intraoral langsung dan pencocokan pada tab Katalog PPK IPM 2020.', 'icd_10': '-', 'icd_9': [], 'no_ppk': None, 'kode_ppk': 'Katalog 123 Penyakit PPK IPM 2020', 'halaman_buku': '1-465', 'anamnesis_ppk': ['Sejak kapan perubahan/lesi ini pertama kali disadari?', 'Apakah disertai nyeri, rasa terbakar, atau perdarahan?', 'Adakah faktor risiko (merokok, trauma lokal, obat-obatan, penyakit sistemik)?'], 'kie': ['Edukasi kebersihan rongga mulut dan kontrol berkala.'], 'prognosis': 'Baik dengan evaluasi dini.', 'daftar_pustaka_ppk': [], 'sumber_tipe': 'PPK IPM 2020 (Daftar Isi) + Daftar Istilah Medis DOCX'}}


def _normalize_key(label: str) -> str:
    return " ".join(str(label or "").strip().lower().replace("_", " ").split())


def lookup_lesion_info(label: str) -> Optional[dict[str, Any]]:
    norm = _normalize_key(label)
    for k, v in CLASSIFICATION_REGISTRY.items():
        if _normalize_key(k) == norm:
            return v
    for k, v in LESION_INFO.items():
        if _normalize_key(k) == norm:
            return v
    for k, v in PPK_FULL_ENTRIES.items():
        if _normalize_key(k) == norm or _normalize_key(v.get("nama_klinis", "")) == norm:
            return {
                "nama_klinis": v.get("nama_klinis", k),
                "awam": v.get("deskripsi", "")[:120],
                "urgensi": v.get("urgensi", "Sedang"),
                "deskripsi": v.get("deskripsi", ""),
                "etiologi": v.get("patofisiologi", ""),
                "tatalaksana": v.get("rekomendasi", ""),
                "banding": "; ".join(v.get("diagnosis_banding", [])),
                "red_flag": "Evaluasi ulang bila lesi menetap >2 minggu.",
                "icd_10": v.get("icd_10", "-"),
                "kode_ppk": v.get("kode_ppk", "-"),
                "halaman_buku": v.get("halaman_buku", "-"),
                "anamnesis_ppk": v.get("anamnesis_ppk", []),
                "sumber_tipe": "PPK IPM 2020 (Lengkap)",
            }
    return None


def get_anamnesis_prompts_for_labels(labels: list[str]) -> dict[str, list[str]]:
    prompts: dict[str, list[str]] = {}
    for lbl in dict.fromkeys([l for l in labels if l]):
        info = lookup_lesion_info(lbl)
        if info and info.get("anamnesis_ppk"):
            prompts[info.get("nama_klinis", lbl)] = list(info["anamnesis_ppk"])
    return prompts


def format_citation_line(info: Optional[dict[str, Any]]) -> str:
    if not info:
        return f"Sumber: {PPK_IPM_SOURCE['sitasi_singkat']}"
    kode = info.get("kode_ppk") or "-"
    hal = info.get("halaman_buku") or "-"
    icd = info.get("icd_10") or "-"
    if hal and hal != "-":
        return f"Sumber: {PPK_IPM_SOURCE['sitasi_singkat']} · Kode: {kode} · Hal. {hal} · ICD-10: {icd}"
    return f"Sumber: {info.get('sumber_tipe', PPK_IPM_SOURCE['sitasi_singkat'])}"

LEGACY_LESION_INFO: dict[str, dict[str, str]] = dict(LESION_INFO)
for _lbl, _val in CLASSIFICATION_REGISTRY.items():
    LESION_INFO[_lbl.lower()] = _val

def _read_groq_key() -> str:
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


GROQ_API_KEY = _read_groq_key()
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
GROQ_INIT_ERROR = ""
MODEL_AI = None

if Groq is not None and GROQ_API_KEY:
    try:
        MODEL_AI = Groq(api_key=GROQ_API_KEY)
    except Exception as _exc:
        GROQ_INIT_ERROR = str(_exc)
        MODEL_AI = None


def _groq_state() -> dict[str, Any]:
    if "groq_state" not in st.session_state:
        st.session_state["groq_state"] = {
            "call_ok": bool(MODEL_AI is not None),
            "last_error": GROQ_INIT_ERROR,
            "diagnostic": {"status": "Belum dites"},
        }
    return st.session_state["groq_state"]


def groq_chat(messages: list[dict[str, str]], max_tokens: int = 1200) -> tuple[Optional[str], str]:
    state = _groq_state()
    if MODEL_AI is None:
        state["call_ok"] = False
        return None, "Groq client belum terinisialisasi."
    try:
        resp = MODEL_AI.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3,
        )
        content = (resp.choices[0].message.content or "").strip()
        state["call_ok"] = True
        state["last_error"] = ""
        state["diagnostic"]["status"] = "BERHASIL"
        return content, ""
    except Exception as exc:
        err = str(exc)
        state["call_ok"] = False
        state["last_error"] = err
        if "model" in err.lower() and ("not found" in err.lower() or "decommissioned" in err.lower()):
            state["diagnostic"]["status"] = "API OK, MODEL TIDAK TERSEDIA"
        else:
            state["diagnostic"]["status"] = "KONEKSI GAGAL"
        return None, err


def test_groq_connection() -> tuple[bool, str]:
    if not GROQ_API_KEY:
        return False, "GROQ_API_KEY belum terpasang di Environment Variables."
    if Groq is None:
        return False, "Paket Python `groq` belum terpasang."
    if MODEL_AI is None:
        return False, f"Inisialisasi Groq gagal: {GROQ_INIT_ERROR or 'kesalahan tidak diketahui'}"
    text, err = groq_chat(
        [{"role": "user", "content": "Balas hanya dengan satu kata: TERHUBUNG"}],
        max_tokens=16,
    )
    if text:
        return True, f"Koneksi Groq aktif ({GROQ_MODEL_NAME}) · Respons: {text}"
    return False, f"Gagal terhubung ke Groq: {err}"


# ============================================================
# 2. TEMA & DESAIN ANTARMUKA (CLINICAL WORKSTATION DESIGN)
# ============================================================
THEMES: dict[str, dict[str, str]] = {
    "terang": {
        "bg": "#F4F7FA",
        "surface": "#FFFFFF",
        "surface2": "#F8FAFC",
        "border": "#E2E8F0",
        "border-strong": "#CBD5E1",
        "text": "#0F172A",
        "text-sec": "#334155",
        "muted": "#64748B",
        "primary": "#026AA2",
        "primary-hover": "#035388",
        "primary-soft": "#F0F9FF",
        "primary-border": "#BAE6FD",
        "on-primary": "#FFFFFF",
        "accent": "#0D9488",
        "accent-soft": "#F0FDFA",
        "ok-border": "#99F6E4",
        "danger": "#DC2626",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.04)",
    },
    "gelap": {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface2": "#1E293B",
        "border": "#1E293B",
        "border-strong": "#334155",
        "text": "#F8FAFC",
        "text-sec": "#CBD5E1",
        "muted": "#94A3B8",
        "primary": "#38BDF8",
        "primary-hover": "#7DD3FC",
        "primary-soft": "rgba(56, 189, 248, 0.12)",
        "primary-border": "rgba(56, 189, 248, 0.30)",
        "on-primary": "#082F49",
        "accent": "#2DD4BF",
        "accent-soft": "rgba(45, 212, 191, 0.12)",
        "ok-border": "rgba(45, 212, 191, 0.30)",
        "danger": "#F87171",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.30)",
    },
}

CSS_BASE = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Workstation Header Bar */
.workstation-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 16px;
    margin-bottom: 1.1rem;
    box-shadow: var(--shadow);
}
.ws-left {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.ws-brand {
    font-weight: 700;
    font-size: .82rem;
    color: var(--primary);
    letter-spacing: .02em;
}
.ws-sep {
    color: var(--border-strong);
    font-weight: 600;
}
.ws-module {
    font-weight: 600;
    font-size: .84rem;
    color: var(--text);
}
.ws-facility {
    font-size: .78rem;
    color: var(--muted);
}
.ws-right {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    font-family: 'JetBrains Mono', monospace;
    font-size: .69rem;
    font-weight: 600;
    color: var(--text-sec);
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #10B981;
}
.status-dot.warn { background-color: #F59E0B; }
.status-dot.info { background-color: var(--primary); }

.clinician-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 3px 10px 3px 4px;
    border-radius: 999px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
}
.clinician-avatar {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background-color: var(--primary-soft);
    border: 1px solid var(--primary-border);
    color: var(--primary);
    font-size: .7rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.clinician-meta { line-height: 1.15; }
.clinician-name { font-size: .76rem; font-weight: 600; color: var(--text); }
.clinician-role { font-size: .67rem; color: var(--muted); }

/* Page Header */
.page-head {
    margin-bottom: 1.05rem;
}
.page-head h1 {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -.02em;
    margin: 0;
    color: var(--text);
}
.page-head p {
    font-size: .87rem;
    color: var(--muted);
    margin: 4px 0 0 0;
}

/* KPI Cards */
.kpi {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
    margin-bottom: .5rem;
}
.kpi-top {
    display: flex;
    align-items: center;
    gap: 10px;
}
.kpi-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.kpi-icon.blue { background-color: var(--primary-soft); color: var(--primary); border: 1px solid var(--primary-border); }
.kpi-icon.teal { background-color: var(--accent-soft); color: var(--accent); border: 1px solid var(--ok-border); }
.kpi-icon.green { background-color: rgba(16, 185, 129, 0.12); color: #059669; border: 1px solid rgba(16, 185, 129, 0.28); }
.kpi-icon.amber { background-color: rgba(245, 158, 11, 0.12); color: #D97706; border: 1px solid rgba(245, 158, 11, 0.28); }
.kpi-icon.red { background-color: rgba(220, 38, 38, 0.12); color: var(--danger); border: 1px solid rgba(220, 38, 38, 0.28); }
.kpi .label {
    font-size: .78rem;
    font-weight: 600;
    color: var(--text-sec);
    margin: 0;
    line-height: 1.2;
}
.kpi .period {
    font-size: .68rem;
    color: var(--muted);
    margin: 2px 0 0 0;
}
.kpi .value {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -.025em;
    margin: 10px 0 2px 0;
    line-height: 1.1;
}
.kpi .sub {
    font-size: .74rem;
    color: var(--muted);
    margin: 0;
}

/* Status Pills */
.pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: .71rem;
    font-weight: 600;
    line-height: 1.4;
}
.pill.neutral { background-color: var(--surface2); color: var(--text-sec); border: 1px solid var(--border); }
.pill.info { background-color: var(--primary-soft); color: var(--primary); border: 1px solid var(--primary-border); }
.pill.low { background-color: rgba(16, 185, 129, 0.12); color: #047857; border: 1px solid rgba(16, 185, 129, 0.30); }
.pill.med { background-color: rgba(245, 158, 11, 0.14); color: #B45309; border: 1px solid rgba(245, 158, 11, 0.32); }
.pill.high { background-color: rgba(220, 38, 38, 0.13); color: #B91C1C; border: 1px solid rgba(220, 38, 38, 0.30); }

/* Stepper */
.stepper {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 1rem;
}
.step-item {
    display: flex;
    align-items: center;
    gap: 10px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    box-shadow: var(--shadow);
}
.step-item.done {
    border-color: var(--primary-border);
    background-color: var(--primary-soft);
}
.step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: .74rem;
    font-weight: 600;
    width: 26px;
    height: 26px;
    border-radius: 7px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    color: var(--text-sec);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-item.done .step-num {
    background-color: var(--primary);
    border-color: var(--primary);
    color: var(--on-primary);
}
.step-title { font-size: .8rem; font-weight: 600; color: var(--text); }
.step-meta { font-size: .71rem; color: var(--muted); }

/* Patient Strip & Vitals */
.patient-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 10px 13px;
    margin-top: 8px;
    border-radius: 9px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    font-size: .81rem;
}
.p-meta { color: var(--muted); font-size: .77rem; }

.vital-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 9px;
    margin: .5rem 0 .85rem 0;
}
.vital-cell {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
}
.vlabel { font-size: .7rem; color: var(--muted); font-weight: 600; margin: 0 0 3px 0; text-transform: uppercase; letter-spacing: .03em; }
.vvalue { font-size: .96rem; font-weight: 700; color: var(--text); margin: 0; }

/* Detection Rows & Verdict */
.det-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 9px 0;
    border-bottom: 1px solid var(--border);
}
.det-row:last-child { border-bottom: none; }
.det-name { font-size: .84rem; font-weight: 600; color: var(--text); }
.det-sub { font-size: .75rem; color: var(--muted); margin-top: 2px; }
.meter {
    width: 84px;
    height: 6px;
    border-radius: 999px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    overflow: hidden;
    margin-bottom: 3px;
}
.meter span {
    display: block;
    height: 100%;
    background-color: var(--primary);
}

.verdict {
    margin-top: 12px;
    padding: 14px 16px;
    border-radius: 10px;
    background-color: var(--primary-soft);
    border: 1px solid var(--primary-border);
    border-left: 4px solid var(--primary);
}
.verdict.u-tinggi { border-left-color: var(--danger); }
.verdict.u-sedang { border-left-color: #D97706; }
.verdict.u-rendah { border-left-color: var(--accent); }
.verdict .v-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
}
.verdict .title { font-size: .85rem; font-weight: 700; color: var(--text); margin: 0; }
.verdict .body { font-size: .85rem; color: var(--text-sec); line-height: 1.6; margin: 0; }

/* Progress Bars (Triage Stratification) */
.prog-row { margin-bottom: 11px; }
.prog-row:last-child { margin-bottom: 0; }
.prog-head { display: flex; justify-content: space-between; font-size: .78rem; margin-bottom: 4px; }
.prog-title { font-weight: 600; color: var(--text-sec); }
.prog-meta { color: var(--muted); font-family: 'JetBrains Mono', monospace; font-size: .73rem; }
.prog-track { height: 7px; border-radius: 999px; background-color: var(--surface2); overflow: hidden; }
.prog-fill { height: 100%; border-radius: 999px; background-color: var(--primary); }

/* Sidebar Navigation */
section[data-testid="stSidebar"] {
    background-color: var(--surface);
    border-right: 1px solid var(--border);
}
.brand-box {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 6px 4px 14px 4px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 10px;
}
.brand-mark-box {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background-color: var(--primary);
    color: var(--on-primary);
    font-size: 1.25rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.brand-title { font-size: 1rem; font-weight: 700; color: var(--text); letter-spacing: .01em; line-height: 1.1; }
.brand-sub { font-size: .7rem; color: var(--muted); margin-top: 2px; }

.nav-section {
    font-size: .67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .06em;
    color: var(--muted);
    margin: 14px 4px 6px 4px;
}
.nav-section.first { margin-top: 4px; }

section[data-testid="stSidebar"] div[data-testid="stButton"] button {
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 9px !important;
    padding: .46rem .78rem !important;
    font-size: .83rem !important;
    font-weight: 600 !important;
    margin-bottom: 2px !important;
    border: 1px solid transparent !important;
    background-color: transparent !important;
    color: var(--text-sec) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
    background-color: var(--surface2) !important;
    color: var(--text) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {
    background-color: var(--primary-soft) !important;
    border-color: var(--primary-border) !important;
    color: var(--primary) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] p {
    color: var(--primary) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button::before {
    content: "";
    display: inline-block;
    width: 15px;
    height: 15px;
    margin-right: 9px;
    background-color: currentColor;
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    flex-shrink: 0;
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
}

/* Sidebar Bottom Utility Footer */
.sidebar-sep {
    border-top: 1px solid var(--border);
    margin: 18px 0 10px 0;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    gap: .45rem !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stButton"] button {
    justify-content: center !important;
    text-align: center !important;
    border: 1px solid var(--border-strong) !important;
    background-color: var(--surface) !important;
    color: var(--text) !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stButton"] button::before {
    display: none !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button p {
    text-align: center !important;
    justify-content: center !important;
    font-size: .75rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button:hover {
    border-color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button:hover p {
    color: var(--primary) !important;
}

/* ============================================================
   MAIN CONTENT BUTTONS
   ============================================================ */
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
.stApp [data-testid="stMain"] button[kind="secondary"],
.stApp [data-testid="stMain"] .stDownloadButton > button {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: .82rem !important;
    padding: .46rem .95rem !important;
    border: 1px solid var(--border-strong) !important;
    background-color: var(--surface) !important;
    color: var(--text) !important;
    box-shadow: var(--shadow);
    transition: all .14s ease;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"] p,
.stApp [data-testid="stMain"] button[kind="secondary"] p,
.stApp [data-testid="stMain"] .stDownloadButton > button p {
    color: var(--text) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover,
.stApp [data-testid="stMain"] button[kind="secondary"]:hover,
.stApp [data-testid="stMain"] .stDownloadButton > button:hover {
    border-color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover p,
.stApp [data-testid="stMain"] button[kind="secondary"]:hover p,
.stApp [data-testid="stMain"] .stDownloadButton > button:hover p {
    color: var(--primary) !important;
}

.stApp [data-testid="stMain"] button[data-testid="stBaseButton-primary"],
.stApp [data-testid="stMain"] button[kind="primary"] {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: .82rem !important;
    padding: .46rem .95rem !important;
    background-color: var(--primary) !important;
    color: var(--on-primary) !important;
    border: 1px solid var(--primary) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stMain"] button[kind="primary"] p {
    color: var(--on-primary) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover,
.stApp [data-testid="stMain"] button[kind="primary"]:hover {
    background-color: var(--primary-hover) !important;
    border-color: var(--primary-hover) !important;
}

button:focus-visible, a:focus-visible, input:focus-visible {
    outline: 2px solid var(--primary) !important;
    outline-offset: 2px;
}

/* Inputs */
input, textarea, [data-baseweb="select"] > div {
    border-radius: 9px !important;
    background-color: var(--surface) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    font-size: .86rem !important;
}
[data-testid="stWidgetLabel"] p {
    font-size: .79rem;
    font-weight: 600;
    color: var(--text-sec);
    margin-bottom: .16rem;
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: .8rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid var(--border);
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 16px;
    font-weight: 600;
    font-size: .83rem;
    color: var(--muted);
}
.stTabs [aria-selected="true"] {
    color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
    border-bottom: 2px solid var(--primary) !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: .95rem; }

/* Expanders & Tables */
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    background-color: var(--surface);
    margin-bottom: .15rem;
}
[data-testid="stExpander"] summary { padding: .52rem .85rem !important; }
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}
hr { border-color: var(--border); margin: .85rem 0; }
[data-testid="stCameraInput"] button { border-radius: 8px !important; }

/* Hospital Login Portal */
.login-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 11px 20px;
    margin-bottom: 1.3rem;
    box-shadow: var(--shadow);
}
.login-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 4px 10px;
    border-radius: 6px;
    background-color: var(--primary-soft);
    border: 1px solid var(--primary-border);
    color: var(--primary);
    font-family: 'JetBrains Mono', monospace;
    font-size: .71rem;
    font-weight: 600;
    letter-spacing: .04em;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.auth-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.5rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -.035em;
    line-height: 1.06;
    margin: 0;
}
.auth-title span { color: var(--primary); }
.auth-sub {
    font-size: 1rem;
    color: var(--text-sec);
    margin: 8px 0 0 0;
    font-weight: 600;
}
.auth-lede {
    color: var(--muted);
    font-size: .89rem;
    margin: 10px 0 0 0;
    max-width: 56ch;
    line-height: 1.62;
}
.spec-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
    margin: 20px 0 0 0;
}
.spec-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
    box-shadow: var(--shadow);
}
.spec-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem;
    font-weight: 600;
    color: var(--primary);
    text-transform: uppercase;
    letter-spacing: .03em;
}
.spec-title {
    font-size: .85rem;
    font-weight: 600;
    color: var(--text);
    margin-top: 4px;
}
.spec-desc {
    font-size: .76rem;
    color: var(--muted);
    margin-top: 3px;
    line-height: 1.45;
}
.pipeline-box {
    margin-top: 16px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
}
.pipeline-head {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .04em;
    margin-bottom: 10px;
}
.pipeline-steps {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr;
    align-items: center;
    gap: 8px;
}
.pipe-node {
    background-color: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
}
.pipe-node.primary {
    background-color: var(--primary-soft);
    border-color: var(--primary-border);
}
.pipe-node.accent {
    background-color: var(--accent-soft);
    border-color: var(--ok-border);
}
.pipe-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: .7rem;
    font-weight: 600;
    color: var(--primary);
}
.pipe-node.accent .pipe-tag { color: var(--accent); }
.pipe-lbl {
    font-size: .75rem;
    color: var(--text-sec);
    margin-top: 2px;
}
.pipe-arrow {
    font-family: 'JetBrains Mono', monospace;
    color: var(--muted);
    font-weight: 600;
    font-size: .85rem;
}
.login-security-note {
    margin-top: 12px;
    padding: 10px 13px;
    border-radius: 8px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    font-size: .76rem;
    color: var(--muted);
    line-height: 1.48;
}

@media (max-width: 900px) {
    .stepper { grid-template-columns: 1fr 1fr; }
    .spec-grid { grid-template-columns: 1fr; }
    .pipeline-steps { grid-template-columns: 1fr; }
    .pipe-arrow { display: none; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
footer, #MainMenu { visibility: hidden; }
"""


def theme_css(theme_name: str) -> str:
    tokens = THEMES.get(theme_name, THEMES["terang"])
    root = ":root{\n" + "\n".join(f"  --{k}: {v};" for k, v in tokens.items()) + "\n}"
    return f"<style>{root}\n{CSS_BASE}</style>"


# ============================================================
# 3. LAPISAN DATABASE
# ============================================================
def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)


def get_conn() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id           TEXT PRIMARY KEY,
    username     TEXT UNIQUE NOT NULL,
    pw_hash      TEXT NOT NULL,
    pw_salt      TEXT NOT NULL,
    iterations   INTEGER NOT NULL DEFAULT 200000,
    full_name    TEXT NOT NULL,
    role         TEXT,
    institution  TEXT,
    is_admin     INTEGER NOT NULL DEFAULT 0,
    theme        TEXT NOT NULL DEFAULT 'terang',
    pref         TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL,
    last_login   TEXT
);

CREATE TABLE IF NOT EXISTS patients (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    code        TEXT NOT NULL,
    name        TEXT NOT NULL,
    birth_year  INTEGER,
    sex         TEXT,
    contact     TEXT,
    med_history TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE(user_id, code),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exams (
    id            TEXT PRIMARY KEY,
    user_id       TEXT NOT NULL,
    patient_id    TEXT,
    created_at    TEXT NOT NULL,
    exam_date     TEXT NOT NULL,
    model_version TEXT,
    conf_thr      REAL,
    iou_thr       REAL,
    file_name     TEXT,
    image_path    TEXT,
    annot_path    TEXT,
    n_detections  INTEGER DEFAULT 0,
    max_conf      REAL DEFAULT 0,
    urgency       TEXT,
    synthesis     TEXT,
    o_onset       TEXT, l_location TEXT, d_duration TEXT, c_character TEXT,
    a_aggravating TEXT, r_relieving TEXT, t_timing TEXT, s_severity INTEGER DEFAULT 0,
    bp_systolic   INTEGER, bp_diastolic INTEGER, pulse_rate INTEGER, resp_rate INTEGER,
    weight_kg     REAL, height_cm REAL, bmi REAL,
    ai_provider   TEXT, ai_model TEXT, ai_pipeline_version TEXT, knowledge_version TEXT,
    agent1_json   TEXT, agent2_json TEXT,
    clinician_note TEXT,
    source_citations TEXT,
    workflow_mode TEXT,
    is_demo       INTEGER DEFAULT 0,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id         TEXT PRIMARY KEY,
    exam_id    TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    label      TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    FOREIGN KEY(exam_id) REFERENCES exams(id) ON DELETE CASCADE,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS activity (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    ts      TEXT NOT NULL,
    action  TEXT NOT NULL,
    detail  TEXT
);

CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);

CREATE INDEX IF NOT EXISTS ix_exams_user ON exams(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS ix_det_user ON detections(user_id, label);
CREATE INDEX IF NOT EXISTS ix_pat_user ON patients(user_id, name);
"""

EXAM_VITAL_COLUMNS = {
    "bp_systolic": "INTEGER", "bp_diastolic": "INTEGER", "pulse_rate": "INTEGER",
    "resp_rate": "INTEGER", "weight_kg": "REAL", "height_cm": "REAL", "bmi": "REAL",
    "ai_provider": "TEXT", "ai_model": "TEXT", "ai_pipeline_version": "TEXT",
    "knowledge_version": "TEXT", "agent1_json": "TEXT", "agent2_json": "TEXT",
    "source_citations": "TEXT", "workflow_mode": "TEXT",
}


def _ensure_exam_vital_columns(conn: sqlite3.Connection) -> None:
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(exams)")}
    for col, sqltype in EXAM_VITAL_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE exams ADD COLUMN {col} {sqltype}")


def init_db() -> None:
    with closing(get_conn()) as conn:
        conn.executescript(SCHEMA)
        _ensure_exam_vital_columns(conn)
        conn.commit()


def meta_get(key: str) -> Optional[str]:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return row["v"] if row else None


def meta_set(key: str, value: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value))
        conn.commit()


def log_activity(user_id: Optional[str], action: str, detail: str = "") -> None:
    with closing(get_conn()) as conn:
        conn.execute(
            "INSERT INTO activity(user_id, ts, action, detail) VALUES(?,?,?,?)",
            (user_id, datetime.now().isoformat(timespec="seconds"), action, detail),
        )
        conn.commit()


# ---------- Autentikasi ----------
def hash_password(password: str, salt: Optional[str] = None, iterations: int = 200_000) -> tuple[str, str, int]:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations)
    return dk.hex(), salt, iterations


def password_issues(pw: str) -> list[str]:
    issues = []
    if len(pw) < 8:
        issues.append("minimal 8 karakter")
    if pw.isdigit() or pw.isalpha():
        issues.append("gabungkan huruf dan angka")
    if pw.lower() in {"password", "12345678", "qwerty123", "mammouth"}:
        issues.append("terlalu umum")
    return issues


def create_user(username: str, password: str, full_name: str, role: str, institution: str = "") -> tuple[bool, str]:
    username = username.strip().lower()
    if not username.isidentifier() and not username.replace(".", "").replace("_", "").isalnum():
        return False, "Username hanya boleh berisi huruf, angka, titik, dan garis bawah."
    if len(username) < 3:
        return False, "Username minimal 3 karakter."
    issues = password_issues(password)
    if issues:
        return False, "Kata sandi " + ", ".join(issues) + "."

    pw_hash, salt, iters = hash_password(password)
    with closing(get_conn()) as conn:
        first_user = conn.execute("SELECT COUNT(*) c FROM users").fetchone()["c"] == 0
        try:
            conn.execute(
                """INSERT INTO users(id, username, pw_hash, pw_salt, iterations, full_name, role,
                                     institution, is_admin, theme, pref, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    uuid.uuid4().hex, username, pw_hash, salt, iters, full_name.strip(),
                    role.strip() or "Klinisi", institution.strip(), 1 if first_user else 0,
                    "terang", "{}", datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            return False, "Username sudah dipakai. Pilih yang lain."
    log_activity(None, "register", username)
    return True, "Akun dibuat. Silakan masuk."


def verify_login(username: str, password: str) -> Optional[sqlite3.Row]:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT * FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
        if row is None:
            return None

        ok = False
        if row["iterations"] == 0:
            ok = hmac.compare_digest(row["pw_hash"], hashlib.sha256(password.encode()).hexdigest())
            if ok:
                new_hash, new_salt, iters = hash_password(password)
                conn.execute(
                    "UPDATE users SET pw_hash=?, pw_salt=?, iterations=? WHERE id=?",
                    (new_hash, new_salt, iters, row["id"]),
                )
        else:
            calc, _, _ = hash_password(password, row["pw_salt"], row["iterations"])
            ok = hmac.compare_digest(calc, row["pw_hash"])

        if not ok:
            return None

        conn.execute("UPDATE users SET last_login=? WHERE id=?", (datetime.now().isoformat(timespec="seconds"), row["id"]))
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    log_activity(row["id"], "login", username)
    return row


def change_password(user_id: str, old_pw: str, new_pw: str) -> tuple[bool, str]:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if row is None:
            return False, "Akun tidak ditemukan."
        if row["iterations"] == 0:
            ok = hmac.compare_digest(row["pw_hash"], hashlib.sha256(old_pw.encode()).hexdigest())
        else:
            calc, _, _ = hash_password(old_pw, row["pw_salt"], row["iterations"])
            ok = hmac.compare_digest(calc, row["pw_hash"])
        if not ok:
            return False, "Kata sandi lama tidak cocok."
        issues = password_issues(new_pw)
        if issues:
            return False, "Kata sandi baru " + ", ".join(issues) + "."
        h, s, i = hash_password(new_pw)
        conn.execute("UPDATE users SET pw_hash=?, pw_salt=?, iterations=? WHERE id=?", (h, s, i, user_id))
        conn.commit()
    log_activity(user_id, "ganti_sandi", "")
    return True, "Kata sandi diperbarui."


def update_profile(user_id: str, full_name: str, role: str, institution: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute(
            "UPDATE users SET full_name=?, role=?, institution=? WHERE id=?",
            (full_name.strip(), role.strip(), institution.strip(), user_id),
        )
        conn.commit()


def set_user_pref(user_id: str, **kwargs) -> None:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT pref, theme FROM users WHERE id=?", (user_id,)).fetchone()
        if row is None:
            return
        pref = json.loads(row["pref"] or "{}")
        theme = kwargs.pop("theme", None)
        pref.update(kwargs)
        if theme:
            conn.execute("UPDATE users SET pref=?, theme=? WHERE id=?", (json.dumps(pref), theme, user_id))
        else:
            conn.execute("UPDATE users SET pref=? WHERE id=?", (json.dumps(pref), user_id))
        conn.commit()


def get_user(user_id: str) -> Optional[sqlite3.Row]:
    with closing(get_conn()) as conn:
        return conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()


# ---------- Pasien ----------
def list_patients(user_id: str) -> pd.DataFrame:
    with closing(get_conn()) as conn:
        return pd.read_sql(
            """SELECT p.*, (SELECT COUNT(*) FROM exams e WHERE e.patient_id = p.id) AS n_exams,
                      (SELECT MAX(e.exam_date) FROM exams e WHERE e.patient_id = p.id) AS last_exam
               FROM patients p WHERE p.user_id = ? ORDER BY p.name COLLATE NOCASE""",
            conn, params=(user_id,),
        )


def add_patient(user_id: str, code: str, name: str, birth_year, sex: str, contact: str, med: str) -> tuple[bool, str]:
    if not name.strip():
        return False, "Nama pasien wajib diisi."
    code = (code or "").strip() or f"RM-{secrets.token_hex(2).upper()}"
    with closing(get_conn()) as conn:
        try:
            conn.execute(
                """INSERT INTO patients(id,user_id,code,name,birth_year,sex,contact,med_history,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, user_id, code, name.strip(), birth_year or None, sex,
                 contact.strip(), med.strip(), datetime.now().isoformat(timespec="seconds")),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            return False, f"Nomor rekam medis “{code}” sudah dipakai di akun ini."
    log_activity(user_id, "pasien_baru", code)
    return True, f"Pasien {name.strip()} tersimpan."


def update_patient(user_id: str, pid: str, **fields) -> None:
    allowed = ["code", "name", "birth_year", "sex", "contact", "med_history"]
    sets = [f"{k}=?" for k in fields if k in allowed]
    vals = [fields[k] for k in fields if k in allowed]
    if not sets:
        return
    with closing(get_conn()) as conn:
        conn.execute(f"UPDATE patients SET {', '.join(sets)} WHERE id=? AND user_id=?", (*vals, pid, user_id))
        conn.commit()


def delete_patient(user_id: str, pid: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM patients WHERE id=? AND user_id=?", (pid, user_id))
        conn.commit()
    log_activity(user_id, "pasien_hapus", pid)


# ---------- Pemeriksaan ----------
def save_exam(user_id: str, exam: dict, detections: list[dict]) -> str:
    exam_id = exam.get("id") or uuid.uuid4().hex
    call_ok = _groq_state()["call_ok"]
    with closing(get_conn()) as conn:
        conn.execute(
            """INSERT INTO exams(id,user_id,patient_id,created_at,exam_date,model_version,conf_thr,iou_thr,
                                 file_name,image_path,annot_path,n_detections,max_conf,urgency,synthesis,
                                 o_onset,l_location,d_duration,c_character,a_aggravating,r_relieving,t_timing,
                                 s_severity,bp_systolic,bp_diastolic,pulse_rate,resp_rate,weight_kg,height_cm,bmi,
                                 ai_provider,ai_model,ai_pipeline_version,knowledge_version,agent1_json,agent2_json,
                                 clinician_note,is_demo)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                exam_id, user_id, exam.get("patient_id"), datetime.now().isoformat(timespec="seconds"),
                exam.get("exam_date", datetime.now().strftime("%Y-%m-%d")), exam.get("model_version"),
                exam.get("conf_thr"), exam.get("iou_thr"), exam.get("file_name"), exam.get("image_path"),
                exam.get("annot_path"), len(detections), exam.get("max_conf", 0.0), exam.get("urgency"),
                exam.get("synthesis"), exam.get("o_onset", "-"), exam.get("l_location", "-"),
                exam.get("d_duration", "-"), exam.get("c_character", "-"), exam.get("a_aggravating", "-"),
                exam.get("r_relieving", "-"), exam.get("t_timing", "-"), int(exam.get("s_severity", 0) or 0),
                exam.get("bp_systolic"), exam.get("bp_diastolic"), exam.get("pulse_rate"), exam.get("resp_rate"),
                exam.get("weight_kg"), exam.get("height_cm"), exam.get("bmi"),
                exam.get("ai_provider", "groq" if call_ok else "fallback"),
                exam.get("ai_model", GROQ_MODEL_NAME if call_ok else ""),
                exam.get("ai_pipeline_version", AI_PIPELINE_VERSION),
                exam.get("knowledge_version", KNOWLEDGE_VERSION),
                exam.get("agent1_json", ""), exam.get("agent2_json", ""),
                exam.get("clinician_note", ""), int(exam.get("is_demo", 0)),
            ),
        )
        for d in detections:
            conn.execute(
                "INSERT INTO detections(id,exam_id,user_id,label,confidence,x1,y1,x2,y2) VALUES(?,?,?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, exam_id, user_id, d["label"], float(d["confidence"]),
                 d.get("x1"), d.get("y1"), d.get("x2"), d.get("y2")),
            )
        conn.commit()
    return exam_id


def load_exams(user_id: str, patient_id: Optional[str] = None) -> pd.DataFrame:
    with closing(get_conn()) as conn:
        q = """SELECT e.*, p.name AS patient_name, p.code AS patient_code,
                      (SELECT GROUP_CONCAT(d.label, ', ') FROM detections d WHERE d.exam_id = e.id) AS labels
               FROM exams e LEFT JOIN patients p ON p.id = e.patient_id
               WHERE e.user_id = ?"""
        params: list = [user_id]
        if patient_id:
            q += " AND e.patient_id = ?"
            params.append(patient_id)
        q += " ORDER BY e.created_at DESC"
        return pd.read_sql(q, conn, params=tuple(params))


def load_detections(user_id: str) -> pd.DataFrame:
    with closing(get_conn()) as conn:
        return pd.read_sql(
            """SELECT d.*, e.exam_date, e.s_severity, e.model_version, e.is_demo, e.patient_id
               FROM detections d JOIN exams e ON e.id = d.exam_id
               WHERE d.user_id = ?""",
            conn, params=(user_id,),
        )


def get_exam(user_id: str, exam_id: str) -> Optional[dict]:
    with closing(get_conn()) as conn:
        row = conn.execute(
            """SELECT e.*, p.name AS patient_name, p.code AS patient_code, p.birth_year, p.sex
               FROM exams e LEFT JOIN patients p ON p.id = e.patient_id
               WHERE e.id=? AND e.user_id=?""",
            (exam_id, user_id),
        ).fetchone()
        if row is None:
            return None
        dets = conn.execute(
            "SELECT label, confidence FROM detections WHERE exam_id=? AND user_id=? ORDER BY confidence DESC",
            (exam_id, user_id),
        ).fetchall()
    out = dict(row)
    out["detections"] = [dict(d) for d in dets]
    return out


def delete_exam(user_id: str, exam_id: str) -> None:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT image_path, annot_path FROM exams WHERE id=? AND user_id=?", (exam_id, user_id)).fetchone()
        conn.execute("DELETE FROM exams WHERE id=? AND user_id=?", (exam_id, user_id))
        conn.commit()
    if row:
        for p in (row["image_path"], row["annot_path"]):
            try:
                if p and Path(p).exists():
                    Path(p).unlink()
            except OSError:
                pass
    log_activity(user_id, "periksa_hapus", exam_id)


def wipe_user_data(user_id: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM detections WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM exams WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM patients WHERE user_id=?", (user_id,))
        conn.commit()
    folder = IMG_DIR / user_id
    if folder.exists():
        for f in folder.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            folder.rmdir()
        except OSError:
            pass
    log_activity(user_id, "hapus_semua_data", "")


def delete_account(user_id: str) -> None:
    wipe_user_data(user_id)
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM users WHERE id=?", (user_id,))
        conn.commit()


def migrate_legacy() -> Optional[str]:
    if meta_get("legacy_migrated") == "1" or not LEGACY_DB.exists() or LEGACY_DB.resolve() == DB_FILE.resolve():
        return None
    try:
        with closing(sqlite3.connect(LEGACY_DB)) as old:
            old.row_factory = sqlite3.Row
            tables = {r["name"] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"users", "emr_logs"} <= tables:
                meta_set("legacy_migrated", "1")
                return None

            with closing(get_conn()) as conn:
                id_map: dict[str, str] = {}
                n_user = n_exam = 0
                for u in old.execute("SELECT * FROM users"):
                    exists = conn.execute("SELECT id FROM users WHERE username=?", (u["username"],)).fetchone()
                    if exists:
                        id_map[u["username"]] = exists["id"]
                        continue
                    uid = uuid.uuid4().hex
                    id_map[u["username"]] = uid
                    conn.execute(
                        """INSERT INTO users(id,username,pw_hash,pw_salt,iterations,full_name,role,institution,
                                             is_admin,theme,pref,created_at)
                           VALUES(?,?,?,?,0,?,?,'',0,'terang','{}',?)""",
                        (uid, u["username"], u["password"], "", u["full_name"], u["role"],
                         datetime.now().isoformat(timespec="seconds")),
                    )
                    n_user += 1

                for r in old.execute("SELECT * FROM emr_logs"):
                    uid = id_map.get(r["user_id"])
                    if not uid:
                        continue
                    exam_id = uuid.uuid4().hex
                    label = (r["lesi_terdeteksi"] or "").strip()
                    conf = float(r["confidence"] or 0)
                    has_det = bool(label and label.lower() != "tidak terdeteksi")
                    conn.execute(
                        """INSERT INTO exams(id,user_id,patient_id,created_at,exam_date,model_version,conf_thr,iou_thr,
                                             file_name,image_path,annot_path,n_detections,max_conf,urgency,synthesis,
                                             o_onset,l_location,d_duration,c_character,a_aggravating,r_relieving,
                                             t_timing,s_severity,clinician_note,is_demo)
                           VALUES(?,?,NULL,?,?,?,NULL,NULL,?,NULL,NULL,?,?,?,?,?,?,?,?,?,?,?,?,'',0)""",
                        (exam_id, uid, f"{r['tanggal']}T{r['waktu']}", r["tanggal"], r["model_version"],
                         r["nama_file"], 1 if has_det else 0, conf,
                         LESION_INFO.get(label.lower(), {}).get("urgensi", "Rendah"),
                         r["suspek_diagnosis"], r["o_onset"], r["l_location"], r["d_duration"], r["c_character"],
                         r["a_aggravating"], r["r_relieving"], r["t_timing"], int(r["s_severity"] or 0)),
                    )
                    if has_det:
                        conn.execute(
                            "INSERT INTO detections(id,exam_id,user_id,label,confidence) VALUES(?,?,?,?,?)",
                            (uuid.uuid4().hex, exam_id, uid, label, conf),
                        )
                    n_exam += 1

                conn.commit()
        meta_set("legacy_migrated", "1")
        if n_user or n_exam:
            return f"Data versi lama dipindahkan: {n_user} akun, {n_exam} pemeriksaan."
        return None
    except Exception as exc:
        meta_set("legacy_migrated", "1")
        return f"Migrasi data lama dilewati ({exc})."


# ============================================================
# 4. MESIN AI & SINTESIS KLINIS (ONNX Runtime + Groq Dual-Agent)
# ============================================================
def find_weights(version: str) -> Optional[Path]:
    for cand in MODEL_FILES.get(version, ["best.onnx"]):
        p = Path(cand)
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner=False)
def load_model(version: str, weight_path: str) -> Optional[dict[str, Any]]:
    if ort is None or not weight_path:
        return None
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            weight_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = session.get_inputs()[0]
        shape = inp.shape
        imgsz = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640

        names: dict[int, str] = {i: lbl for i, lbl in enumerate(DEMO_LABELS)}
        meta = session.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            try:
                parsed = ast.literal_eval(meta["names"])
                if isinstance(parsed, dict):
                    names = {int(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, list):
                    names = {i: str(v) for i, v in enumerate(parsed)}
            except Exception:
                pass

        return {
            "session": session,
            "input_name": inp.name,
            "imgsz": imgsz,
            "names": names,
        }
    except Exception:
        return None


def _letterbox(img_rgb: np.ndarray, new_size: int = 640) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img_rgb.shape[:2]
    ratio = min(new_size / w, new_size / h)
    new_unpad = (int(round(w * ratio)), int(round(h * ratio)))
    dw = (new_size - new_unpad[0]) / 2.0
    dh = (new_size - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        resized = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_rgb

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, ratio, (dw, dh)


def run_inference(model: dict[str, Any], image: Image.Image, conf: float, iou: float) -> tuple[list[dict], Optional[Image.Image]]:
    session = model["session"]
    input_name = model["input_name"]
    imgsz = model["imgsz"]
    names = model["names"]

    img_rgb = np.array(image.convert("RGB"))
    orig_h, orig_w = img_rgb.shape[:2]

    padded, ratio, (pad_x, pad_y) = _letterbox(img_rgb, imgsz)
    blob = padded.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    outputs = session.run(None, {input_name: blob})
    preds = outputs[0]
    if preds.ndim == 3:
        if preds.shape[1] < preds.shape[2]:
            preds = np.transpose(preds, (0, 2, 1))
        preds = preds[0]

    boxes_xywh: list[list[float]] = []
    boxes_xyxy: list[list[float]] = []
    scores: list[float] = []
    class_ids: list[int] = []
    already_nms = False

    if len(preds) > 0:
        if preds.shape[1] == 6:
            already_nms = True
            for row in preds:
                score = float(row[4])
                if score < conf:
                    continue
                cid = int(row[5])
                x1 = max(0.0, min(float(orig_w), (float(row[0]) - pad_x) / ratio))
                y1 = max(0.0, min(float(orig_h), (float(row[1]) - pad_y) / ratio))
                x2 = max(0.0, min(float(orig_w), (float(row[2]) - pad_x) / ratio))
                y2 = max(0.0, min(float(orig_h), (float(row[3]) - pad_y) / ratio))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                boxes_xyxy.append([x1, y1, x2, y2])
                scores.append(score)
                class_ids.append(cid)
        else:
            norm_coords = float(np.max(preds[:, :4])) <= 1.5
            for row in preds:
                cls_scores = row[4:]
                if cls_scores.size == 0:
                    continue
                cls_id = int(np.argmax(cls_scores))
                score = float(cls_scores[cls_id])
                if score < conf:
                    continue

                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if norm_coords:
                    cx *= imgsz
                    cy *= imgsz
                    bw *= imgsz
                    bh *= imgsz

                x1 = max(0.0, min(float(orig_w), (cx - bw / 2.0 - pad_x) / ratio))
                y1 = max(0.0, min(float(orig_h), (cy - bh / 2.0 - pad_y) / ratio))
                x2 = max(0.0, min(float(orig_w), (cx + bw / 2.0 - pad_x) / ratio))
                y2 = max(0.0, min(float(orig_h), (cy + bh / 2.0 - pad_y) / ratio))

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                boxes_xyxy.append([x1, y1, x2, y2])
                scores.append(score)
                class_ids.append(cls_id)

    dets: list[dict] = []
    canvas = img_rgb.copy()
    palette = [
        (2, 132, 199),
        (13, 148, 136),
        (217, 119, 6),
        (220, 38, 38),
        (5, 150, 105),
        (79, 70, 229),
        (190, 24, 93),
        (14, 116, 144),
    ]

    if boxes_xywh:
        if already_nms:
            flat_idx = list(range(len(boxes_xywh)))
        else:
            indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf, iou)
            flat_idx = np.array(indices).flatten().tolist() if len(indices) > 0 else []

        if flat_idx:
            thickness = max(2, int(round(min(orig_w, orig_h) / 280)))
            font_scale = max(0.48, min(orig_w, orig_h) / 950.0)
            for idx in flat_idx:
                cid = class_ids[idx]
                label = names.get(cid, f"kelas_{cid}")
                score = scores[idx]
                x1, y1, x2, y2 = boxes_xyxy[idx]
                dets.append({
                    "label": label,
                    "confidence": score,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })

                color = palette[cid % len(palette)]
                p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
                cv2.rectangle(canvas, p1, p2, color, thickness)

                tag = f"{label} {score * 100:.0f}%"
                (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
                ly1 = max(0, p1[1] - th - baseline - 6)
                ly2 = ly1 + th + baseline + 6
                cv2.rectangle(canvas, (p1[0], ly1), (min(orig_w, p1[0] + tw + 8), ly2), color, -1)
                cv2.putText(
                    canvas,
                    tag,
                    (p1[0] + 4, ly2 - baseline - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

    dets.sort(key=lambda d: d["confidence"], reverse=True)
    annotated = Image.fromarray(canvas)
    return dets, annotated


def run_demo_inference(image: Image.Image, conf: float) -> tuple[list[dict], Image.Image]:
    rng = random.Random(hash(image.tobytes()[:2048]) & 0xFFFF)
    n = rng.choice([0, 1, 1, 2, 2, 3])
    w, h = image.size
    dets = []
    for label in rng.sample(DEMO_LABELS, k=min(n, len(DEMO_LABELS))):
        c = round(rng.uniform(max(conf, 0.3), 0.96), 4)
        x1, y1 = rng.uniform(0.05, 0.5) * w, rng.uniform(0.05, 0.5) * h
        dets.append({
            "label": label, "confidence": c,
            "x1": x1, "y1": y1, "x2": x1 + 0.3 * w, "y2": y1 + 0.28 * h,
        })
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets, image.copy()


def urgency_of(labels: list[str], severity: int = 0) -> str:
    rank = 0
    for lb in labels:
        rank = max(rank, URGENCY_RANK.get(LESION_INFO.get(lb.lower(), {}).get("urgensi", "Rendah"), 1))
    if severity >= 7:
        rank = max(rank, 3)
    elif severity >= 4:
        rank = max(rank, 2)
    return RANK_URGENCY.get(rank, "Rendah") if rank else "Rendah"


def fallback_synthesize(detections: list[dict], anam: dict) -> str:
    sev = int(anam.get("s_severity", 0) or 0)
    char = str(anam.get("c_character", "")).lower()
    onset = str(anam.get("o_onset", "")).lower()
    aggr = str(anam.get("a_aggravating", "")).lower()

    if not detections:
        if sev >= 4:
            return (
                f"Tidak ada anomali visual yang terdeteksi, namun pasien melaporkan nyeri VAS {sev}/10. "
                "Pertimbangkan sumber non-visual: pulpa, periodontal, sendi temporomandibula, atau nyeri rujukan. "
                "Lanjutkan pemeriksaan klinis langsung dan radiografis."
            )
        return (
            "Tidak ada anomali visual yang terdeteksi pada citra ini. Hasil negatif tidak menyingkirkan penyakit — "
            "sesuaikan dengan keluhan dan pemeriksaan klinis langsung."
        )

    lines = []
    for d in detections:
        key = d["label"].lower()
        info = LESION_INFO.get(key, {})
        nama = info.get("nama_klinis", d["label"])
        conf_txt = f"{d['confidence']*100:.0f}%"

        if key == "karies":
            if sev >= 6 or "denyut" in char or "spontan" in char or "malam" in char:
                lines.append(
                    f"{nama} ({conf_txt}) dengan nyeri berat/spontan — arahkan ke pulpitis ireversibel; "
                    "perlu tes vitalitas dan radiograf periapikal."
                )
            elif sev >= 3 or "ngilu" in char or "manis" in char or "dingin" in aggr:
                lines.append(
                    f"{nama} ({conf_txt}) dengan hipersensitivitas yang mereda setelah stimulus dihilangkan — "
                    "arahkan ke pulpitis reversibel."
                )
            else:
                lines.append(f"{nama} ({conf_txt}) tanpa keluhan nyeri — karies asimtomatik; tentukan kedalaman secara klinis.")
        elif key in {"ulkus traumatikus", "cheek biting"}:
            lama = any(t in onset for t in ["minggu", "bulan", "tahun"])
            if lama:
                lines.append(
                    f"{nama} ({conf_txt}) yang menetap lebih dari dua minggu — wajib evaluasi ulang dan "
                    "pertimbangkan biopsi untuk menyingkirkan keganasan."
                )
            elif sev >= 5:
                lines.append(
                    f"{nama} ({conf_txt}) fase akut dengan nyeri VAS {sev}/10 — eliminasi faktor trauma dan "
                    "berikan topikal analgesik."
                )
            else:
                lines.append(f"{nama} ({conf_txt}) indolen atau dalam fase penyembuhan — cukup observasi dan habit breaking.")
        elif key == "stain calculus":
            lines.append(
                f"{nama} ({conf_txt}) — indikasi scaling dan root planing; periksa perdarahan gingiva dan "
                "kedalaman poket sebagai tanda periodontitis."
            )
        elif key == "coated tongue":
            extra = " Disertai keluhan nyeri, pertimbangkan kandidiasis." if sev >= 3 else ""
            lines.append(f"{nama} ({conf_txt}) — perbaiki kebersihan lidah dan telusuri xerostomia.{extra}")
        else:
            lines.append(f"{nama} ({conf_txt}) — {info.get('tatalaksana', 'observasi klinis').split('.')[0]}.")

    return " ".join(f"{i}. {t}" for i, t in enumerate(lines, 1))


def agent1_anamnesis(anam: dict) -> str:
    """Kecerdasan 1: Mensintesis suspek diagnosis murni dari data Anamnesis (OLD CARTS)."""
    if MODEL_AI is None:
        _groq_state()["call_ok"] = False
        return "Kecerdasan 1 tidak aktif (Groq API Key tidak tersedia)."

    sev = int(anam.get("s_severity", 0) or 0)
    anam_payload = f"""
- Onset: {anam.get("o_onset", "-")}
- Lokasi: {anam.get("l_location", "-")}
- Durasi: {anam.get("d_duration", "-")}
- Karakteristik: {anam.get("c_character", "-")}
- Memperberat: {anam.get("a_aggravating", "-")}
- Meredakan: {anam.get("r_relieving", "-")}
- Waktu: {anam.get("t_timing", "-")}
- Skala Nyeri (VAS): {sev}/10
    """
    prompt = f"""
    Tugas Anda HANYA menganalisis keluhan pasien berikut tanpa melihat gambar klinis,
    lalu berikan 1-2 suspek diagnosis awal berdasarkan gejala tersebut.

    DATA ANAMNESIS:
    {anam_payload}

    Jawab dengan alasan singkat, padat, dan profesional (1 paragraf).
    """
    text, error = groq_chat(
        [
            {"role": "system", "content": "Anda adalah KECERDASAN 1 (Ahli Analisis Anamnesis) untuk sistem skrining kedokteran gigi."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1200,
    )
    if text:
        return text
    return f"Kecerdasan 1 tidak tersedia: {error}. Sistem melanjutkan dengan alur fallback."


def agent2_sync(agent1_text: str, detections: list[dict]) -> str:
    """Kecerdasan 2: Mensinkronisasi suspek dari Kecerdasan 1 dengan deteksi visual YOLO."""
    if MODEL_AI is None:
        _groq_state()["call_ok"] = False
        return "Kecerdasan 2 tidak aktif."

    if not detections:
        distribusi = "Tidak ada lesi terdeteksi secara visual pada gambar ini."
    else:
        distribusi = "\n".join(
            f"- Lesi {d['label']} (Keyakinan: {d['confidence']*100:.1f}%)"
            for d in detections
        )

    prompt = f"""
    Anda menerima Suspek Diagnosis Awal dari Kecerdasan 1 (berbasis anamnesis) dan Hasil Deteksi dari model YOLO (berbasis foto).

    SUSPEK AWAL KECERDASAN 1:
    {agent1_text}

    HASIL DETEKSI VISUAL (YOLO):
    {distribusi}

    Tugas Anda:
    1. Sinkronkan apakah hasil visual YOLO mengonfirmasi, membantah, atau menambah informasi dari suspek awal Kecerdasan 1.
    2. Berikan SINTESIS KLINIS AKHIR (1-2 paragraf profesional berbahasa Indonesia).
    3. Bedakan antara probabilitas diagnosis dan angka keyakinan objek YOLO.
    """
    text, error = groq_chat(
        [
            {"role": "system", "content": "Anda adalah KECERDASAN 2 (Ahli Sinkronisasi Klinis). Jangan menyatakan diagnosis definitif, sebutkan sebagai kemungkinan. Jika data kurang, sarankan pemeriksaan klinis."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1200,
    )
    if text:
        return esc_multiline(text)
    return f"Kecerdasan 2 tidak tersedia: {error}. Sistem menggunakan fallback berbasis aturan."


# ============================================================
# 5. UTILITAS & KOMPONEN UI KLINIS
# ============================================================
def esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def esc_multiline(val: Any) -> str:
    return esc(val).replace("\n", "<br>")


def initials_of(name: str) -> str:
    parts = [p[0].upper() for p in (name or "").split() if p and p[0].isalnum()]
    return "".join(parts[:2]) or "KL"


def show_image(img, caption: str = "") -> None:
    try:
        st.image(img, caption=caption or None, width="stretch")
    except TypeError:
        st.image(img, caption=caption or None)


def enhance(img: Image.Image, brightness: float, contrast: float, sharpness: float, auto: bool) -> Image.Image:
    out = ImageOps.exif_transpose(img)
    if auto:
        out = ImageOps.autocontrast(out, cutoff=1)
    if brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if sharpness != 1.0:
        out = ImageEnhance.Sharpness(out).enhance(sharpness)
    return out


def store_image(user_id: str, exam_id: str, img: Image.Image, kind: str) -> str:
    folder = IMG_DIR / user_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{exam_id}_{kind}.jpg"
    copy = img.convert("RGB")
    copy.thumbnail((1400, 1400))
    copy.save(path, "JPEG", quality=88, optimize=True)
    return str(path)


def load_stored(path: Optional[str]) -> Optional[Image.Image]:
    if path and Path(path).exists():
        try:
            with Image.open(path) as im:
                return im.copy()
        except Exception:
            return None
    return None


def img_to_b64(path: Optional[str], max_px: int = 900) -> Optional[str]:
    img = load_stored(path)
    if img is None:
        return None
    img = img.convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def pill(text: str, tone: str = "neutral") -> str:
    return f"<span class='pill {tone}'>{esc(text)}</span>"


def urgency_tone(u: Optional[str]) -> str:
    if not u:
        return "neutral"
    return {"Tinggi": "high", "Sedang–Tinggi": "high", "Sedang": "med", "Rendah": "low"}.get(u, "neutral")


def compute_bmi(weight_kg: Optional[float], height_cm: Optional[float]) -> Optional[float]:
    try:
        w, h = float(weight_kg or 0), float(height_cm or 0)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return round(w / ((h / 100) ** 2), 2)


def bmi_category(bmi: Optional[float], age_years: Optional[int] = None) -> tuple[str, str]:
    if bmi is None:
        return "—", "neutral"
    if age_years is not None and age_years < 18:
        return "BMI-for-age diperlukan", "med"
    if bmi < 18.5:
        return "Berat badan kurang", "med"
    if bmi < 23:
        return "Berat badan normal", "low"
    if bmi < 25:
        return "Berat badan lebih", "med"
    if bmi < 30:
        return "Obesitas I", "high"
    return "Obesitas II", "high"


PAGE_LABELS = {
    "Ringkasan": "Ringkasan Klinis",
    "Skrining": "Deteksi Foto & Skrining",
    "Pasien": "Direktori Pasien",
    "Rekam_medis": "Arsip Rekam Medis",
    "Analitik": "Analitik Epidemiologi",
    "Ensiklopedia": "Formularium Lesi",
    "Pengaturan": "Pengaturan Workstation",
}


def render_workstation_bar(user: dict, weights: Optional[Path]) -> None:
    facility = user.get("institution") or "Unit Skrining Gigi & Mulut"
    active_lbl = PAGE_LABELS.get(st.session_state.page, st.session_state.page)
    ai_ok = MODEL_AI is not None
    ai_chip = (
        f"<span class='status-chip'><span class='status-dot'></span>GROQ CDSS</span>"
        if ai_ok else
        "<span class='status-chip'><span class='status-dot warn'></span>RULE PROTOCOL</span>"
    )
    if weights:
        cv_chip = f"<span class='status-chip'><span class='status-dot info'></span>{esc(st.session_state.model_version)} READY</span>"
    elif st.session_state.demo_mode:
        cv_chip = "<span class='status-chip'><span class='status-dot warn'></span>SIMULATION</span>"
    else:
        cv_chip = "<span class='status-chip'><span class='status-dot warn'></span>NO WEIGHTS</span>"

    ini = initials_of(user["full_name"])
    role_txt = user.get("role") or "Klinisi"
    profile_chip = (
        f"<div class='clinician-pill'>"
        f"<span class='clinician-avatar'>{esc(ini)}</span>"
        f"<div class='clinician-meta'>"
        f"<div class='clinician-name'>{esc(user['full_name'])}</div>"
        f"<div class='clinician-role'>{esc(role_txt)}</div>"
        f"</div></div>"
    )

    st.markdown(
        f"<div class='workstation-bar'>"
        f"<div class='ws-left'>"
        f"<span class='ws-brand'>MAMMOUTH EHR</span>"
        f"<span class='ws-sep'>/</span>"
        f"<span class='ws-module'>{esc(active_lbl)}</span>"
        f"<span class='ws-sep'>·</span>"
        f"<span class='ws-facility'>{esc(facility)}</span>"
        f"</div>"
        f"<div class='ws-right'>{cv_chip}{ai_chip}{profile_chip}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def page_head(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-head'><div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div>",
        unsafe_allow_html=True,
    )


KPI_ICONS = {
    "clipboard": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><path d='M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2'/><rect x='8' y='2' width='8' height='4' rx='1'/></svg>",
    "users": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/><circle cx='9' cy='7' r='4'/><path d='M22 21v-2a4 4 0 0 0-3-3.87'/><path d='M16 3.13a4 4 0 0 1 0 7.75'/></svg>",
    "alert": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/><line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/></svg>",
    "activity": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>",
}


def kpi(
    label: str,
    value: str,
    sub: str = "",
    color: str = "text",
    icon: str = "clipboard",
    icon_tone: str = "blue",
    period: str = "Akumulasi unit",
) -> None:
    svg = KPI_ICONS.get(icon, KPI_ICONS["clipboard"])
    st.markdown(
        f"<div class='kpi'>"
        f"<div class='kpi-top'>"
        f"<div class='kpi-icon {icon_tone}'>{svg}</div>"
        f"<div><p class='label'>{esc(label)}</p><p class='period'>{esc(period)}</p></div>"
        f"</div>"
        f"<p class='value' style='color:var(--{color})'>{esc(value)}</p>"
        f"<p class='sub'>{esc(sub)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def build_report_html(exam: dict, clinician: str, institution: str) -> str:
    b64 = img_to_b64(exam.get("annot_path") or exam.get("image_path"))
    img_block = (
        f"<img src='data:image/jpeg;base64,{b64}' alt='Citra pemeriksaan'>"
        if b64 else "<p class='muted'>Citra tidak tersimpan pada pemeriksaan ini.</p>"
    )
    rows = "".join(
        f"<tr><td>{esc(d['label'])}</td><td>{esc(LESION_INFO.get(d['label'].lower(), {}).get('nama_klinis', '—'))}</td>"
        f"<td class='num'>{d['confidence']*100:.1f}%</td></tr>"
        for d in exam.get("detections", [])
    ) or "<tr><td colspan='3' class='muted'>Tidak ada anomali terdeteksi.</td></tr>"

    olds = [
        ("Onset", "o_onset"), ("Lokasi", "l_location"), ("Durasi", "d_duration"), ("Karakter", "c_character"),
        ("Memperberat", "a_aggravating"), ("Meredakan", "r_relieving"), ("Waktu", "t_timing"),
    ]
    anam_rows = "".join(f"<tr><th>{esc(lab)}</th><td>{esc(exam.get(k) or '—')}</td></tr>" for lab, k in olds)
    anam_rows += f"<tr><th>Skala nyeri</th><td>{int(exam.get('s_severity', 0) or 0)}/10</td></tr>"

    age_years = None
    if pd.notna(exam.get("birth_year")):
        try:
            age_years = max(0, datetime.now().year - int(exam["birth_year"]))
        except (TypeError, ValueError):
            age_years = None

    has_vitals = any(
        exam.get(k) for k in ("bp_systolic", "bp_diastolic", "pulse_rate", "resp_rate", "weight_kg", "height_cm", "bmi")
    )
    vital_section = ""
    if has_vitals:
        cat, _ = bmi_category(exam.get("bmi"), age_years)
        bmi_txt = f"{exam['bmi']:.1f} kg/m² ({cat})" if exam.get("bmi") else "—"
        vital_rows = (
            f"<tr><th>Tekanan darah</th><td>{esc(exam.get('bp_systolic') or '—')}/{esc(exam.get('bp_diastolic') or '—')} mmHg</td></tr>"
            f"<tr><th>Nadi</th><td>{esc(exam.get('pulse_rate') or '—')} x/menit</td></tr>"
            f"<tr><th>Frekuensi napas</th><td>{esc(exam.get('resp_rate') or '—')} x/menit</td></tr>"
            f"<tr><th>Berat badan</th><td>{esc(exam.get('weight_kg') or '—')} kg</td></tr>"
            f"<tr><th>Tinggi badan</th><td>{esc(exam.get('height_cm') or '—')} cm</td></tr>"
            f"<tr><th>Indeks massa tubuh (IMT)</th><td>{esc(bmi_txt)}</td></tr>"
        )
        vital_section = f"<h2>Tanda-tanda vital</h2>\n<table>{vital_rows}</table>"

    demo_note = (
        "<p class='warn'>Pemeriksaan ini dijalankan dalam mode simulasi/demo. Kotak deteksi bukan keluaran model klinis.</p>"
    ) if exam.get("is_demo") else ""

    birth_txt = str(int(exam["birth_year"])) if pd.notna(exam.get("birth_year")) else "—"
    synth_html = exam.get("synthesis") or "—"
    note_html = f"<h2>Catatan pemeriksa</h2><p>{esc_multiline(exam.get('clinician_note'))}</p>" if exam.get("clinician_note") else ""

    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<title>Laporan Klinis MAMMOUTH — {esc(exam.get('id','')[:8].upper())}</title>
<style>
  @page {{ margin: 16mm; }}
  body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; color: #0F172A; line-height: 1.55; max-width: 820px; margin: 0 auto; padding: 24px; }}
  header {{ border-bottom: 2px solid #026AA2; padding-bottom: 14px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; }}
  .mark {{ font-size: 1.45rem; font-weight: 700; color: #026AA2; letter-spacing: .01em; }}
  .submark {{ font-size: .78rem; color: #64748B; text-transform: uppercase; letter-spacing: .05em; margin-top: 2px; }}
  .meta {{ text-align: right; font-size: .8rem; color: #475569; font-family: monospace; }}
  h2 {{ font-size: .9rem; text-transform: uppercase; letter-spacing: .05em; color: #026AA2; margin: 24px 0 8px; border-bottom: 1px solid #E2E8F0; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .86rem; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #E2E8F0; vertical-align: top; }}
  th {{ width: 170px; color: #475569; font-weight: 600; background: #F8FAFC; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: monospace; }}
  img {{ width: 100%; border-radius: 8px; border: 1px solid #CBD5E1; margin-top: 8px; }}
  .synth {{ background: #F0F9FF; border-left: 4px solid #026AA2; padding: 14px 16px; border-radius: 6px; font-size: .88rem; }}
  .muted {{ color: #64748B; }}
  .warn {{ background: #FFFBEB; border-left: 4px solid #D97706; padding: 10px 14px; border-radius: 6px; font-size: .84rem; }}
  footer {{ margin-top: 32px; padding-top: 12px; border-top: 1px solid #E2E8F0; font-size: .74rem; color: #64748B; }}
  .sign {{ margin-top: 36px; font-size: .85rem; }}
  @media print {{ body {{ padding: 0; }} }}
</style></head><body>
<header>
  <div><div class="mark">MAMMOUTH CLINICAL</div><div class="submark">Laporan Skrining Rongga Mulut</div></div>
  <div class="meta">DOC-ID: {esc(exam.get('id','')[:8].upper())}<br>TGL: {esc(exam.get('exam_date',''))}</div>
</header>
{demo_note}
<h2>Identitas Pasien & Pemeriksa</h2>
<table>
  <tr><th>Pasien</th><td>{esc(exam.get('patient_name') or 'Tanpa identitas')} ({esc(exam.get('patient_code') or '—')})</td></tr>
  <tr><th>Tahun lahir</th><td>{esc(birth_txt)}</td></tr>
  <tr><th>Jenis kelamin</th><td>{esc(exam.get('sex') or '—')}</td></tr>
  <tr><th>Pemeriksa</th><td>{esc(clinician)}{(' · ' + esc(institution)) if institution else ''}</td></tr>
</table>
{vital_section}
<h2>Citra Intraoral & Temuan Deteksi</h2>
{img_block}
<table style="margin-top:14px">
  <thead><tr><th style="width:auto">Kelas Model</th><th style="width:auto">Nomenklatur Klinis</th><th class="num">Keyakinan</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
<h2>Anamnesis Terstruktur (OLD CARTS)</h2>
<table>{anam_rows}</table>
<h2>Sintesis Klinis (Decision Support)</h2>
<div class="synth">{synth_html}</div>
{note_html}
<div class="sign">Tingkat Prioritas Tindak Lanjut: <strong>{esc(exam.get('urgency') or '—')}</strong><br><br><br>
  ______________________________<br>{esc(clinician)}</div>
<footer>
  Dihasilkan oleh MAMMOUTH v{APP_VERSION} · Arsitektur {esc(exam.get('model_version') or '—')} ·
  Conf {esc(exam.get('conf_thr') or '—')} / IoU {esc(exam.get('iou_thr') or '—')}.
  Referensi klinis: {esc(PPK_IPM_SOURCE['sitasi_lengkap'])}. Dokumen ini merupakan alat bantu skrining klinis. Diagnosis definitif ditegakkan oleh dokter gigi melalui pemeriksaan langsung.
</footer></body></html>"""


def build_export_zip(user_id: str, include_images: bool = True) -> bytes:
    exams = load_exams(user_id)
    dets = load_detections(user_id)
    pats = list_patients(user_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pemeriksaan.csv", exams.to_csv(index=False))
        z.writestr("deteksi.csv", dets.to_csv(index=False))
        z.writestr("pasien.csv", pats.to_csv(index=False))
        z.writestr(
            "README.txt",
            f"Ekspor data MAMMOUTH v{APP_VERSION}\n"
            f"Dibuat: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Berisi seluruh data milik satu akun: pasien, pemeriksaan, deteksi"
            f"{', dan citra' if include_images else ''}.\n",
        )
        if include_images:
            folder = IMG_DIR / user_id
            if folder.exists():
                for f in folder.glob("*.jpg"):
                    z.write(f, f"citra/{f.name}")
    return buf.getvalue()


# ============================================================
# 6. SESI & HALAMAN MASUK (HOSPITAL WORKSTATION LOGIN)
# ============================================================
st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

DEFAULTS = {
    "user": None,
    "theme": "terang",
    "page": "Skrining",
    "pending_batch": [],
    "screening_step": 1,
    "selected_patient_id": None,
    "anamnesis": {},
    "vitals": {},
    "active_patient": None,
    "last_batch": [],
    "open_exam": None,
    "model_version": "YOLOv8",
    "conf_thr": 0.25,
    "iou_thr": 0.45,
    "demo_mode": False,
    "login_fails": 0,
    "migration_note": None,
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

if st.session_state.page == "Rekam medis":
    st.session_state.page = "Rekam_medis"

if st.session_state.migration_note is None:
    st.session_state.migration_note = migrate_legacy() or ""

st.markdown(theme_css(st.session_state.theme), unsafe_allow_html=True)


def render_login() -> None:
    st.markdown("<style>section[data-testid='stSidebar']{display:none}</style>", unsafe_allow_html=True)

    st.markdown(
        f"<div class='login-topbar'>"
        f"<div class='ws-left'>"
        f"<span class='ws-brand'>{APP_NAME} CLINICAL WORKSTATION</span>"
        f"<span class='ws-sep'>·</span>"
        f"<span class='ws-facility'>Oral Pathology & Decision Support System</span>"
        f"</div>"
        f"<div class='ws-right'>"
        f"<span class='status-chip'><span class='status-dot'></span>SYSTEM ONLINE · v{APP_VERSION}</span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    left, gap, right = st.columns([1.22, 0.06, 0.92], gap="large")

    with left:
        st.markdown(
            f"<div class='login-eyebrow'>CLINICAL WORKSTATION · V{APP_VERSION}</div>"
            f"<h1 class='auth-title'>{APP_NAME} <span>HEALTH</span></h1>"
            f"<p class='auth-sub'>{APP_TAGLINE}</p>"
            f"<p class='auth-lede'>Platform pendukung keputusan klinis untuk skrining lesi rongga mulut. "
            f"Mengintegrasikan deteksi citra intraoral berbasis computer vision dengan anamnesis OLD CARTS "
            f"dan tanda-tanda vital dalam satu rekam medis pasien yang terisolasi per akun.</p>"
            f"<div class='spec-grid'>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 01 · VISION</div><div class='spec-title'>Deteksi 23 Kelas Lesi & Normal</div><div class='spec-desc'>Karies, ulkus traumatikus, kalkulus, torus, hingga variasi mukosa normal.</div></div>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 02 · INTAKE</div><div class='spec-title'>OLD CARTS & Tanda Vital</div><div class='spec-desc'>Pencatatan keluhan terstruktur, tekanan darah, nadi, respirasi, dan IMT otomatis.</div></div>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 03 · CDSS</div><div class='spec-title'>Sintesis Dual-Agent AI</div><div class='spec-desc'>Korelasi objektif antara gejala anamnesis dan temuan bounding-box visual.</div></div>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 04 · EHR</div><div class='spec-title'>Rekam Medis & Laporan</div><div class='spec-desc'>Arsip pasien terisolasi per akun, ekspor CSV/XLSX/ZIP, serta laporan siap cetak.</div></div>"
            f"</div>"
            f"<div class='pipeline-box'>"
            f"<div class='pipeline-head'>Alur Kerja Skrining Terintegrasi</div>"
            f"<div class='pipeline-steps'>"
            f"<div class='pipe-node primary'><div class='pipe-tag'>01 · YOLO CV</div><div class='pipe-lbl'>Lokalisasi 23 kelas lesi & normal</div></div>"
            f"<div class='pipe-arrow'>&rarr;</div>"
            f"<div class='pipe-node'><div class='pipe-tag'>02 · OLD CARTS</div><div class='pipe-lbl'>Anamnesis nyeri &amp; tanda vital</div></div>"
            f"<div class='pipe-arrow'>&rarr;</div>"
            f"<div class='pipe-node accent'><div class='pipe-tag'>03 · GROQ CDSS</div><div class='pipe-lbl'>Sintesis klinis &amp; prioritas triase</div></div>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with right:
        with st.container(border=True):
            tab_in, tab_new = st.tabs(["Akses Klinisi", "Registrasi Akun"])

            with tab_in:
                with st.form("form_login"):
                    st.markdown("### Masuk ke Workstation")
                    st.caption("Masukkan kredensial klinisi Anda untuk membuka direktori pasien dan rekam medis.")
                    u = st.text_input("Username", placeholder="mis. drg.rina")
                    p = st.text_input("Kata sandi", type="password", placeholder="Masukkan kata sandi")
                    if st.form_submit_button("Masuk ke Sistem", type="primary", width="stretch"):
                        if st.session_state.login_fails >= 5:
                            st.error("Terlalu banyak percobaan gagal. Muat ulang halaman untuk mencoba lagi.")
                        else:
                            row = verify_login(u, p)
                            if row:
                                st.session_state.user = dict(row)
                                st.session_state.theme = row["theme"] or "terang"
                                pref = json.loads(row["pref"] or "{}")
                                mv = pref.get("model_version", "YOLOv8")
                                st.session_state.model_version = mv if mv in MODEL_FILES else "YOLOv8"
                                st.session_state.conf_thr = pref.get("conf_thr", 0.25)
                                st.session_state.iou_thr = pref.get("iou_thr", 0.45)
                                st.session_state.login_fails = 0
                                st.session_state.pending_batch = []
                                st.session_state.screening_step = 1
                                st.session_state.page = "Skrining"
                                st.rerun()
                            else:
                                st.session_state.login_fails += 1
                                st.error("Username atau kata sandi tidak cocok.")
                if st.session_state.migration_note:
                    st.info(st.session_state.migration_note)

            with tab_new:
                with st.form("form_register"):
                    st.markdown("### Buat Akun Klinisi")
                    st.caption("Setiap akun memiliki ruang penyimpanan rekam medis yang terpisah sepenuhnya.")
                    n = st.text_input("Nama lengkap & gelar", placeholder="drg. Rina Pratiwi")
                    r = st.text_input("Peran klinis", placeholder="Dokter gigi, koas, operator klinis")
                    inst = st.text_input("Rumah sakit / klinik (opsional)", placeholder="RSGM / Klinik Gigi")
                    nu = st.text_input("Username", placeholder="Huruf, angka, titik, atau garis bawah")
                    np1 = st.text_input("Kata sandi", type="password", placeholder="Minimal 8 karakter, huruf dan angka")
                    np2 = st.text_input("Ulangi kata sandi", type="password")
                    if st.form_submit_button("Daftarkan Akun", type="primary", width="stretch"):
                        if not all([n.strip(), r.strip(), nu.strip(), np1]):
                            st.warning("Lengkapi nama, peran, username, dan kata sandi.")
                        elif np1 != np2:
                            st.warning("Kedua kata sandi belum sama.")
                        else:
                            ok, msg = create_user(nu, np1, n, r, inst)
                            (st.success if ok else st.error)(msg)
                            if ok:
                                st.info("Buka tab Akses Klinisi untuk masuk.")

            st.markdown(
                "<div class='login-security-note'>"
                "<strong>Isolasi Data Klinis:</strong> Seluruh data pasien, citra intraoral, dan log pemeriksaan "
                "terisolasi per akun klinisi. Sistem ini merupakan alat bantu skrining dan bukan pengganti diagnosis definitif."
                "</div>",
                unsafe_allow_html=True,
            )


# ============================================================
# 7. SIDEBAR (CLEAN STRUCTURED NAVIGATION RAIL)
# ============================================================
NAV_SECTIONS = [
    ("Pelayanan Klinis", [
        ("Skrining", "Deteksi Foto"),
        ("Ringkasan", "Ringkasan"),
        ("Pasien", "Daftar Pasien"),
        ("Rekam_medis", "Rekam Medis"),
    ]),
    ("Mutu & Referensi", [
        ("Analitik", "Analitik Klinis"),
        ("Ensiklopedia", "Formularium Lesi"),
    ]),
    ("Sistem", [
        ("Pengaturan", "Pengaturan"),
    ]),
]


def render_sidebar(user: dict) -> None:
    with st.sidebar:
        st.markdown(
            f"<div class='brand-box'>"
            f"<div class='brand-mark-box'>+</div>"
            f"<div><div class='brand-title'>{APP_NAME}</div>"
            f"<div class='brand-sub'>Clinical Workstation v{APP_VERSION}</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        for idx, (section_title, items) in enumerate(NAV_SECTIONS):
            first_cls = " first" if idx == 0 else ""
            st.markdown(f"<div class='nav-section{first_cls}'>{esc(section_title)}</div>", unsafe_allow_html=True)
            for key, label in items:
                active = st.session_state.page == key
                if st.button(
                    label,
                    key=f"nav_{key}",
                    width="stretch",
                    type="primary" if active else "secondary",
                ):
                    st.session_state.page = key
                    st.rerun()

        st.markdown("<div class='sidebar-sep'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            mode_label = "Mode Gelap" if st.session_state.theme == "terang" else "Mode Terang"
            if st.button(mode_label, key="btn_theme", width="stretch", help="Ganti tema antarmuka"):
                st.session_state.theme = "gelap" if st.session_state.theme == "terang" else "terang"
                set_user_pref(user["id"], theme=st.session_state.theme)
                st.rerun()
        with c2:
            if st.button("Keluar", key="btn_logout", width="stretch"):
                set_user_pref(
                    user["id"],
                    model_version=st.session_state.model_version,
                    conf_thr=st.session_state.conf_thr,
                    iou_thr=st.session_state.iou_thr,
                )
                log_activity(user["id"], "logout", "")
                for k in ["user", "anamnesis", "vitals", "active_patient", "last_batch", "open_exam", "pending_batch", "screening_step", "selected_patient_id"]:
                    st.session_state[k] = DEFAULTS[k]
                st.rerun()


# ============================================================
# 8. HALAMAN: RINGKASAN (CLINICAL COMMAND CENTER)
# ============================================================
def page_overview(user: dict, weights: Optional[Path]) -> None:
    page_head(
        "Ringkasan Klinis",
        "Ikhtisar beban pemeriksaan, antrean tindak lanjut, dan distribusi temuan patologi.",
    )

    qa1, qa2, qa3, _ = st.columns([1.2, 1.2, 1.2, 1.4])
    with qa1:
        if st.button("+ Sesi Skrining Baru", type="primary", width="stretch"):
            st.session_state.page = "Skrining"
            st.rerun()
    with qa2:
        if st.button("+ Registrasi Pasien", width="stretch"):
            st.session_state.page = "Pasien"
            st.rerun()
    with qa3:
        if st.button("Buka Arsip Rekam Medis", width="stretch"):
            st.session_state.page = "Rekam_medis"
            st.rerun()

    exams = load_exams(user["id"])
    dets = load_detections(user["id"])
    pats = list_patients(user["id"])

    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    recent = exams[exams["exam_date"] >= week_ago] if not exams.empty else exams
    urgent = exams[exams["urgency"].isin(["Tinggi", "Sedang–Tinggi"])] if not exams.empty else exams
    avg_conf = f"{dets['confidence'].mean() * 100:.0f}%" if not dets.empty else "—"
    top = dets["label"].mode()[0].title() if not dets.empty else "Belum ada temuan"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Total Pemeriksaan", f"{len(exams)}", f"+{len(recent)} dalam 7 hari terakhir", "text", "clipboard", "blue", "Hari & minggu ini")
    with c2:
        kpi("Pasien Terdaftar", f"{len(pats)}", "Tersimpan di direktori akun", "text", "users", "teal", "Direktori aktif")
    with c3:
        kpi(
            "Prioritas Tindak Lanjut",
            f"{len(urgent)}",
            "Kategori sedang–tinggi & tinggi",
            "danger" if len(urgent) else "text",
            "alert",
            "red" if len(urgent) else "amber",
            "Antrean triase",
        )
    with c4:
        kpi("Rerata Keyakinan CV", avg_conf, f"Dominan: {top}", "text", "activity", "green", "Performa deteksi")

    if exams.empty:
        left, right = st.columns([1.45, 1], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("### Alur Pemeriksaan Standar")
                st.markdown(
                    "<div class='det-row'><div><div class='det-name'>01 · Registrasi Identitas Pasien</div>"
                    "<div class='det-sub'>Simpan No. Rekam Medis, tahun lahir, dan riwayat sistemik/alergi di menu Daftar Pasien.</div></div>"
                    "<span class='pill info'>Tahap 1</span></div>"
                    "<div class='det-row'><div><div class='det-name'>02 · Pencatatan Vital & OLD CARTS</div>"
                    "<div class='det-sub'>Input hemodinamik, antropometri (IMT otomatis), dan skala nyeri VAS di Sesi Skrining Baru.</div></div>"
                    "<span class='pill neutral'>Tahap 2</span></div>"
                    "<div class='det-row'><div><div class='det-name'>03 · Akuisisi Citra & Sintesis CDSS</div>"
                    "<div class='det-sub'>Unggah foto intraoral untuk deteksi 23 kelas lesi/normal dan sintesis klinis dual-agent AI.</div></div>"
                    "<span class='pill low'>Tahap 3</span></div>",
                    unsafe_allow_html=True,
                )
        with right:
            with st.container(border=True):
                st.markdown("### Kesiapan Workstation")
                w_badge = pill(f"{weights.name}", "low") if weights else pill("Bobot belum terpasang", "med")
                g_badge = pill("Terhubung", "low") if MODEL_AI else pill("Fallback Aktif", "med")
                st.markdown(
                    f"<div class='det-row'><span class='det-sub'>Arsitektur Deteksi</span><span class='det-name mono'>{esc(st.session_state.model_version)}</span></div>"
                    f"<div class='det-row'><span class='det-sub'>Berkas Bobot</span><span class='det-name'>{w_badge}</span></div>"
                    f"<div class='det-row'><span class='det-sub'>Groq Dual-Agent CDSS</span><span class='det-name'>{g_badge}</span></div>"
                    f"<div class='det-row'><span class='det-sub'>Isolasi Penyimpanan</span><span class='det-name mono'>{esc(user['username'])}</span></div>",
                    unsafe_allow_html=True,
                )
        return

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        st.markdown("### Antrean Pemeriksaan Terbaru")
        for _, row in exams.head(6).iterrows():
            with st.container(border=True):
                a, b = st.columns([3.2, 1])
                with a:
                    who = esc(row["patient_name"] or "Pasien Tanpa Identitas")
                    rm = (
                        f"<span class='mono' style='font-size:.75rem;color:var(--primary)'>[{esc(row['patient_code'])}]</span> "
                        if row.get("patient_code") else ""
                    )
                    labels = esc(row["labels"] or "Tidak ada anomali terdeteksi")
                    fname = esc(row["file_name"] or "—")
                    st.markdown(
                        f"{rm}<strong>{who}</strong> &nbsp; {pill(row['urgency'] or 'Rendah', urgency_tone(row['urgency']))}<br>"
                        f"<span class='det-sub'><span class='mono'>{esc(row['exam_date'])}</span> · {labels} · {fname}</span>",
                        unsafe_allow_html=True,
                    )
                with b:
                    if st.button("Buka Rekam", key=f"ov_{row['id']}", width="stretch"):
                        st.session_state.open_exam = row["id"]
                        st.session_state.page = "Rekam_medis"
                        st.rerun()

    with right:
        with st.container(border=True):
            st.markdown("### Distribusi Temuan Patologi")
            if not dets.empty and alt is not None:
                vc = dets["label"].value_counts().reset_index()
                vc.columns = ["label", "jumlah"]
                chart = (
                    alt.Chart(vc)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        x=alt.X("jumlah:Q", title=None),
                        y=alt.Y("label:N", sort="-x", title=None),
                        color=alt.value(THEMES[st.session_state.theme]["primary"]),
                        tooltip=["label", "jumlah"],
                    )
                    .properties(height=max(170, 30 * len(vc)))
                )
                st.altair_chart(chart, width="stretch")
            elif not dets.empty:
                st.bar_chart(dets["label"].value_counts())
            else:
                st.caption("Belum ada temuan positif yang tercatat.")

        with st.container(border=True):
            st.markdown("### Stratifikasi Triase")
            counts = exams["urgency"].fillna("Rendah").value_counts()
            total_ex = max(len(exams), 1)
            for level in ["Tinggi", "Sedang–Tinggi", "Sedang", "Rendah"]:
                cnt = int(counts.get(level, 0))
                pct = int(round(cnt / total_ex * 100))
                st.markdown(
                    f"<div class='prog-row'>"
                    f"<div class='prog-head'><span class='prog-title'>{esc(level)}</span>"
                    f"<span class='prog-meta'>{cnt} kasus ({pct}%)</span></div>"
                    f"<div class='prog-track'><div class='prog-fill' style='width:{pct}%'></div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ============================================================
# 9. HALAMAN: SKRINING (CLINICAL ENCOUNTER WORKFLOW)
# ============================================================
def page_screening(user: dict, model, weights: Optional[Path]) -> None:
    page_head(
        "Sesi Skrining Klinis",
        "Lengkapi tanda vital, anamnesis OLD CARTS, dan citra intraoral untuk menghasilkan sintesis klinis.",
    )

    with st.expander(
        f"Kalibrasi Mesin Computer Vision · {st.session_state.model_version} · "
        f"Conf {st.session_state.conf_thr:.2f} · IoU {st.session_state.iou_thr:.2f}",
        expanded=False,
    ):
        k1, k2, k3 = st.columns([1.2, 1, 1])
        versions = list(MODEL_FILES.keys())
        cur_mv = st.session_state.model_version if st.session_state.model_version in versions else versions[0]
        with k1:
            new_mv = st.selectbox("Arsitektur Model Deteksi", versions, index=versions.index(cur_mv))
            if new_mv != st.session_state.model_version:
                st.session_state.model_version = new_mv
                st.rerun()
            if weights:
                st.caption(f"Bobot terpasang: `{weights.name}`")
            else:
                st.caption("Berkas bobot ONNX belum ditemukan di direktori utama.")
        with k2:
            st.session_state.conf_thr = st.slider(
                "Ambang Keyakinan (Confidence)", 0.05, 0.95, float(st.session_state.conf_thr), 0.05
            )
        with k3:
            st.session_state.iou_thr = st.slider(
                "Ambang IoU (Non-Max Suppression)", 0.05, 0.95, float(st.session_state.iou_thr), 0.05
            )

    demo = st.session_state.demo_mode and model is None
    if model is None and not demo:
        with st.container(border=True):
            st.markdown("### Berkas Bobot Model Belum Terpasang")
            st.write(
                f"Letakkan berkas bobot ONNX untuk {st.session_state.model_version} "
                f"(`{'`, `'.join(MODEL_FILES[st.session_state.model_version])}`) di direktori utama aplikasi, "
                "lalu muat ulang halaman."
            )
            if ort is None:
                st.write("Paket `onnxruntime` juga belum terpasang. Jalankan `pip install onnxruntime`.")
            if st.button("Aktifkan Mode Simulasi (Demo)", help="Menjelajah alur kerja klinis dengan deteksi simulasi"):
                st.session_state.demo_mode = True
                st.rerun()
        return

    if demo:
        st.warning("Mode Simulasi aktif. Kotak deteksi bersifat tiruan dan ditandai pada rekam medis — tidak untuk keputusan klinis.")

    if MODEL_AI is None:
        st.info("Groq API belum terhubung. Sintesis klinis otomatis menggunakan protokol berbasis aturan (fallback).")

    has_vit = bool(st.session_state.vitals)
    has_ana = bool(st.session_state.anamnesis)
    has_res = bool(st.session_state.last_batch)
    st.markdown(
        f"<div class='stepper'>"
        f"<div class='step-item {'done' if has_vit else ''}'><span class='step-num'>01</span><div><div class='step-title'>Identitas & Vital</div><div class='step-meta'>{'Tercatat' if has_vit else 'Opsional'}</div></div></div>"
        f"<div class='step-item {'done' if has_ana else ''}'><span class='step-num'>02</span><div><div class='step-title'>OLD CARTS</div><div class='step-meta'>{'Tercatat' if has_ana else 'Keluhan pasien'}</div></div></div>"
        f"<div class='step-item'><span class='step-num'>03</span><div><div class='step-title'>Citra Intraoral</div><div class='step-meta'>Unggah / Kamera</div></div></div>"
        f"<div class='step-item {'done' if has_res else ''}'><span class='step-num'>04</span><div><div class='step-title'>Sintesis CDSS</div><div class='step-meta'>{'Selesai' if has_res else 'Menunggu proses'}</div></div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    pats = list_patients(user["id"])
    opts = {"— Pemeriksaan Tanpa Identitas Pasien —": None}
    opts.update({f"{r['name']} · {r['code']}": r["id"] for _, r in pats.iterrows()})

    with st.container(border=True):
        c_pat, c_date = st.columns([2.2, 1])
        with c_pat:
            choice = st.selectbox(
                "Pilih Pasien Terdaftar",
                list(opts.keys()),
                help="Kaitkan pemeriksaan ini ke nomor rekam medis pasien.",
            )
            patient_id = opts[choice]
        with c_date:
            exam_date = st.date_input("Tanggal Pemeriksaan", value=datetime.now())

        selected_age = None
        if patient_id:
            try:
                selected_row = pats[pats["id"] == patient_id].iloc[0]
                birth_year = selected_row.get("birth_year")
                if pd.notna(birth_year):
                    selected_age = max(0, datetime.now().year - int(birth_year))
                age_lbl = f"{selected_age} th" if selected_age is not None else "Usia —"
                med_note = selected_row.get("med_history") or "Tidak ada catatan riwayat sistemik/alergi."
                st.markdown(
                    f"<div class='patient-strip'>"
                    f"<div><span class='mono' style='font-weight:600;color:var(--primary)'>{esc(selected_row['code'])}</span> · "
                    f"<strong>{esc(selected_row['name'])}</strong> <span class='p-meta'>({esc(age_lbl)} · {esc(selected_row.get('sex') or '—')})</span></div>"
                    f"<div class='p-meta'><strong>Riwayat Medis:</strong> {esc(med_note)}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            except Exception:
                selected_age = None

    with st.expander("01 · Tanda-Tanda Vital & Antropometri", expanded=not st.session_state.vitals):
        with st.form("form_vitals"):
            curv = st.session_state.vitals
            v1, v2, v3 = st.columns(3, gap="large")
            with v1:
                st.markdown("**Hemodinamik**")
                sistol = st.number_input(
                    "Tekanan Sistolik (mmHg)", min_value=0, max_value=300,
                    value=int(curv.get("bp_systolic") or 0), step=1
                )
                diastol = st.number_input(
                    "Tekanan Diastolik (mmHg)", min_value=0, max_value=200,
                    value=int(curv.get("bp_diastolic") or 0), step=1
                )
            with v2:
                st.markdown("**Frekuensi Kardiorespirasi**")
                nadi = st.number_input(
                    "Nadi (x/menit)", min_value=0, max_value=250,
                    value=int(curv.get("pulse_rate") or 0), step=1
                )
                napas = st.number_input(
                    "Respirasi (x/menit)", min_value=0, max_value=80,
                    value=int(curv.get("resp_rate") or 0), step=1
                )
            with v3:
                st.markdown("**Antropometri**")
                berat = st.number_input(
                    "Berat Badan (kg)", min_value=0.0, max_value=400.0,
                    value=float(curv.get("weight_kg") or 0.0), step=0.1, format="%.1f"
                )
                tinggi = st.number_input(
                    "Tinggi Badan (cm)", min_value=0.0, max_value=250.0,
                    value=float(curv.get("height_cm") or 0.0), step=0.5, format="%.1f"
                )
            vb1, vb2 = st.columns([1, 1])
            with vb1:
                vsaved = st.form_submit_button("Simpan Tanda Vital", type="primary", width="stretch")
            with vb2:
                vcleared = st.form_submit_button("Reset", width="stretch", key="vitals_clear")
            if vsaved:
                bmi_val = compute_bmi(berat, tinggi)
                cat, _ = bmi_category(bmi_val, selected_age)
                st.session_state.vitals = {
                    "bp_systolic": int(sistol) or None,
                    "bp_diastolic": int(diastol) or None,
                    "pulse_rate": int(nadi) or None,
                    "resp_rate": int(napas) or None,
                    "weight_kg": float(berat) or None,
                    "height_cm": float(tinggi) or None,
                    "bmi": bmi_val,
                    "bmi_category": cat,
                }
                st.rerun()
            if vcleared:
                st.session_state.vitals = {}
                st.rerun()

    if st.session_state.vitals:
        v = st.session_state.vitals
        bmi_txt = f"{v['bmi']:.1f}" if v.get("bmi") else "—"
        cat, tone = bmi_category(v.get("bmi"), selected_age)
        unit = "<span style='font-size:.68rem;font-weight:500;color:var(--muted)'>{}</span>"
        st.markdown(
            "<div class='vital-grid'>"
            f"<div class='vital-cell'><p class='vlabel'>Tekanan Darah</p>"
            f"<p class='vvalue'>{v.get('bp_systolic') or '—'}/{v.get('bp_diastolic') or '—'} {unit.format('mmHg')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Nadi</p>"
            f"<p class='vvalue'>{v.get('pulse_rate') or '—'} {unit.format('bpm')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Respirasi</p>"
            f"<p class='vvalue'>{v.get('resp_rate') or '—'} {unit.format('x/mnt')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Berat Badan</p>"
            f"<p class='vvalue'>{v.get('weight_kg') or '—'} {unit.format('kg')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Tinggi Badan</p>"
            f"<p class='vvalue'>{v.get('height_cm') or '—'} {unit.format('cm')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Indeks Massa Tubuh</p>"
            f"<p class='vvalue'>{bmi_txt} {pill(cat, tone)}</p></div>"
            "</div>",
            unsafe_allow_html=True,
        )

    with st.expander("02 · Anamnesis Terstruktur (OLD CARTS)", expanded=not st.session_state.anamnesis):
        with st.form("form_anamnesis"):
            a1, a2 = st.columns(2, gap="large")
            cur = st.session_state.anamnesis
            with a1:
                o = st.text_input("Onset — sejak kapan keluhan muncul", cur.get("o_onset", ""))
                l = st.text_input("Location — regio anatomis / elemen gigi", cur.get("l_location", ""))
                d = st.text_input("Duration — durasi tiap episode", cur.get("d_duration", ""))
                ch = st.text_input("Character — sifat nyeri (tajam, berdenyut, ngilu)", cur.get("c_character", ""))
            with a2:
                ag = st.text_input("Aggravating — faktor pemicu / memperberat", cur.get("a_aggravating", ""))
                rl = st.text_input("Relieving — faktor pereda", cur.get("r_relieving", ""))
                tm = st.text_input("Timing — pola waktu kemunculan", cur.get("t_timing", ""))
                sv = st.slider("Skala Nyeri (VAS 0–10)", 0, 10, int(cur.get("s_severity", 0)))
            b1, b2 = st.columns([1, 1])
            with b1:
                saved = st.form_submit_button("Simpan Anamnesis", type="primary", width="stretch")
            with b2:
                cleared = st.form_submit_button("Reset", width="stretch")
            if saved:
                st.session_state.anamnesis = {
                    "o_onset": o or "-",
                    "l_location": l or "-",
                    "d_duration": d or "-",
                    "c_character": ch or "-",
                    "a_aggravating": ag or "-",
                    "r_relieving": rl or "-",
                    "t_timing": tm or "-",
                    "s_severity": sv,
                }
                st.rerun()
            if cleared:
                st.session_state.anamnesis = {}
                st.rerun()

    if st.session_state.anamnesis:
        a = st.session_state.anamnesis
        st.markdown(
            f"<div class='patient-strip'><div><strong>Ringkasan OLD CARTS:</strong> "
            f"Lokasi <span class='mono'>{esc(a.get('l_location', '-'))}</span> · "
            f"Karakter <span class='mono'>{esc(a.get('c_character', '-'))}</span> · "
            f"Onset <span class='mono'>{esc(a.get('o_onset', '-'))}</span></div>"
            f"<div>{pill('VAS ' + str(a.get('s_severity', 0)) + '/10', 'high' if int(a.get('s_severity', 0)) >= 6 else ('med' if int(a.get('s_severity', 0)) >= 3 else 'low'))}</div></div>",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("### 03 · Akuisisi & Kalibrasi Citra Intraoral")
        tab_up, tab_cam = st.tabs(["Unggah Berkas Citra", "Kamera Intraoral Langsung"])
        raw: list[Image.Image] = []
        names: list[str] = []

        with tab_up:
            files = st.file_uploader(
                "Pilih satu atau beberapa foto klinis",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            for f in files or []:
                try:
                    raw.append(Image.open(f).convert("RGB"))
                    names.append(f.name)
                except Exception:
                    st.error(f"Berkas {f.name} tidak dapat dibaca sebagai citra.")

        with tab_cam:
            shot = st.camera_input("Arahkan kamera intraoral ke regio yang diperiksa", label_visibility="collapsed")
            if shot:
                try:
                    raw.append(Image.open(shot).convert("RGB"))
                    names.append(f"kamera_{datetime.now():%Y%m%d_%H%M%S}.jpg")
                except Exception:
                    st.error("Tangkapan kamera gagal diproses.")

        if not raw:
            st.caption("Unggah foto klinis intraoral (JPG/PNG/WEBP) atau ambil gambar melalui kamera untuk melanjutkan analisis.")
        else:
            st.markdown("**Penyesuaian Pencahayaan & Ketajaman**")
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                bright = st.slider("Kecerahan", 0.5, 2.0, 1.0, 0.05)
            with e2:
                contrast = st.slider("Kontras", 0.5, 2.0, 1.0, 0.05)
            with e3:
                sharp = st.slider("Ketajaman", 0.5, 2.5, 1.0, 0.05)
            with e4:
                auto = st.toggle("Auto-kontras", value=False)

            processed = [enhance(img, bright, contrast, sharp, auto) for img in raw]
            cols = st.columns(min(len(processed), 4))
            for i, img in enumerate(processed):
                with cols[i % len(cols)]:
                    show_image(img, names[i])

            note = st.text_area(
                "Catatan Pemeriksaan Objektif (Opsional)",
                placeholder="Tuliskan hasil palpasi, perkusi, sondasi, vitalitas pulpa, atau rencana rujukan.",
            )

            run = st.button(
                f"Jalankan Deteksi & Sintesis Klinis ({len(processed)} Citra)",
                type="primary",
                width="stretch",
            )

            if run:
                anam = st.session_state.anamnesis
                vit = st.session_state.vitals
                results_view = []

                bar = st.progress(0.0, text="Tahap 1/3 · Kecerdasan 1 menganalisis profil anamnesis...")
                hasil_agen1 = agent1_anamnesis(anam) if not demo else "Mode Simulasi: Suspek anamnesis disimulasikan."
                agen1_ok = False if demo else _groq_state()["call_ok"]

                for i, (img, fname) in enumerate(zip(processed, names), start=1):
                    bar.progress((i - 0.5) / len(processed), text=f"Tahap 2/3 · Deteksi objek patologi pada {fname}...")
                    try:
                        if demo:
                            dets, annotated = run_demo_inference(img, st.session_state.conf_thr)
                        else:
                            dets, annotated = run_inference(model, img, st.session_state.conf_thr, st.session_state.iou_thr)
                    except Exception as exc:
                        st.error(f"{fname} gagal diproses: {exc}")
                        continue

                    bar.progress((i - 0.2) / len(processed), text="Tahap 3/3 · Kecerdasan 2 mensinkronisasi temuan klinis...")
                    if demo or not agen1_ok:
                        hasil_agen2 = esc(fallback_synthesize(dets, anam))
                        groq_used = False
                    else:
                        hasil_agen2 = agent2_sync(hasil_agen1, dets)
                        groq_used = _groq_state()["call_ok"]
                        if not groq_used:
                            hasil_agen2 = esc(fallback_synthesize(dets, anam))

                    exam_id = uuid.uuid4().hex
                    labels = [d["label"] for d in dets]
                    exam = {
                        "id": exam_id,
                        "patient_id": patient_id,
                        "exam_date": exam_date.strftime("%Y-%m-%d"),
                        "model_version": "DEMO" if demo else st.session_state.model_version,
                        "conf_thr": st.session_state.conf_thr,
                        "iou_thr": st.session_state.iou_thr,
                        "file_name": fname,
                        "image_path": store_image(user["id"], exam_id, img, "asli"),
                        "annot_path": store_image(user["id"], exam_id, annotated, "anotasi"),
                        "max_conf": max([d["confidence"] for d in dets], default=0.0),
                        "urgency": urgency_of(labels, int(anam.get("s_severity", 0) or 0)),
                        "synthesis": hasil_agen2,
                        "ai_provider": "groq" if groq_used else "fallback",
                        "ai_model": GROQ_MODEL_NAME if groq_used else "",
                        "ai_pipeline_version": AI_PIPELINE_VERSION,
                        "knowledge_version": KNOWLEDGE_VERSION,
                        "agent1_json": hasil_agen1,
                        "agent2_json": hasil_agen2,
                        "clinician_note": note.strip(),
                        "is_demo": 1 if demo else 0,
                        **anam,
                        **{k: v for k, v in vit.items() if k != "bmi_category"},
                    }
                    save_exam(user["id"], exam, dets)
                    results_view.append({"exam": exam, "dets": dets, "annotated": annotated})

                bar.progress(1.0, text="Selesai")
                bar.empty()
                log_activity(user["id"], "skrining", f"{len(results_view)} citra")
                st.session_state.last_batch = [r["exam"]["id"] for r in results_view]
                st.toast(f"{len(results_view)} pemeriksaan tersimpan ke rekam medis.")

                st.markdown("### 04 · Hasil Skrining & Sintesis Klinis")
                for r in results_view:
                    render_result(user, r["exam"], r["dets"], r["annotated"])
                return

    if st.session_state.last_batch:
        saved_items = []
        for eid in st.session_state.last_batch:
            ex = get_exam(user["id"], eid)
            if ex:
                ann = load_stored(ex.get("annot_path")) or load_stored(ex.get("image_path"))
                if ann is not None:
                    saved_items.append((ex, ex.get("detections", []), ann))
        if saved_items:
            st.markdown("### Hasil Pemeriksaan Sesi Ini")
            for ex, dets_saved, ann in saved_items:
                render_result(user, ex, dets_saved, ann)


def render_result(user: dict, exam: dict, dets: list[dict], annotated: Image.Image) -> None:
    with st.container(border=True):
        head, badge = st.columns([3, 1])
        with head:
            st.markdown(
                f"<span class='mono' style='font-size:.74rem;color:var(--muted)'>EXAM-{esc(exam['id'][:8].upper())}</span>"
                f"<h4 style='margin:2px 0 0 0'>{esc(exam['file_name'])}</h4>",
                unsafe_allow_html=True,
            )
        with badge:
            st.markdown(
                f"<div style='text-align:right;padding-top:6px'>{pill('Prioritas: ' + str(exam['urgency']), urgency_tone(exam['urgency']))}</div>",
                unsafe_allow_html=True,
            )

        img_col, info_col = st.columns([1.08, 1], gap="large")
        with img_col:
            show_image(annotated, "Citra Intraoral Beranotasi")
        with info_col:
            st.markdown("**Temuan Deteksi Visual**")
            if dets:
                for d in dets:
                    info = LESION_INFO.get(d["label"].lower(), {})
                    pct = d["confidence"] * 100
                    st.markdown(
                        f"<div class='det-row'><div><div class='det-name'>{esc(info.get('nama_klinis', d['label']))}</div>"
                        f"<div class='det-sub'>{esc(info.get('awam', d['label']))}</div></div>"
                        f"<div style='text-align:right'><div class='meter'><span style='width:{pct:.0f}%'></span></div>"
                        f"<div class='det-sub mono'>{pct:.1f}%</div></div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    "<div class='det-sub'>Tidak ada lesi yang melampaui ambang keyakinan model.</div>",
                    unsafe_allow_html=True,
                )

        tone = urgency_tone(exam["urgency"])
        cls = {"high": "u-tinggi", "med": "u-sedang", "low": "u-rendah"}.get(tone, "")
        provider_badge = "GROQ DUAL-AGENT CDSS" if exam.get("ai_provider") == "groq" else "CLINICAL RULE PROTOCOL"
        st.markdown(
            f"<div class='verdict {cls}'>"
            f"<div class='v-head'><p class='title'>Sintesis Klinis Terpadu</p>{pill(provider_badge, 'info')}</div>"
            f"<p class='body'>{exam['synthesis']}</p></div>",
            unsafe_allow_html=True,
        )

        if exam.get("agent1_json"):
            with st.expander("Jejak Penalaran Kecerdasan 1 (Analisis Anamnesis Awal)"):
                st.write(exam["agent1_json"])

        if dets:
            with st.expander("Protokol Tatalaksana & Tanda Bahaya (Red Flags)"):
                for d in dets:
                    info = LESION_INFO.get(d["label"].lower())
                    if not info:
                        continue
                    st.markdown(f"**{info['nama_klinis']}** — {info['tatalaksana']}")
                    st.caption(f"Red flag: {info['red_flag']} · Diagnosis banding: {info['banding']}")

        full = get_exam(user["id"], exam["id"])
        if full:
            st.download_button(
                "Unduh Laporan Klinis (HTML / Cetak PDF)",
                data=build_report_html(full, user["full_name"], user.get("institution") or ""),
                file_name=f"laporan_klinis_{exam['id'][:8]}.html",
                mime="text/html",
                key=f"rep_{exam['id']}",
                width="stretch",
            )


# ============================================================
# 10. HALAMAN: PASIEN (HOSPITAL PATIENT DIRECTORY)
# ============================================================
def page_patients(user: dict) -> None:
    page_head("Direktori Pasien", "Manajemen identitas pasien, riwayat sistemik, dan rekam kunjungan klinis.")

    with st.expander("+ Registrasi Pasien Baru", expanded=False):
        with st.form("form_pasien", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                code = st.text_input("Nomor Rekam Medis (No. RM)", placeholder="Otomatis jika dikosongkan")
                name = st.text_input("Nama Lengkap Pasien")
            with c2:
                by = st.number_input("Tahun Lahir", min_value=1900, max_value=datetime.now().year, value=1995, step=1)
                sex = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki", "Tidak disebutkan"])
            with c3:
                contact = st.text_input("Nomor Kontak / Telepon", placeholder="08xx-xxxx-xxxx")
                med = st.text_area(
                    "Riwayat Medis & Alergi",
                    placeholder="Alergi obat, hipertensi, diabetes, obat rutin",
                    height=88,
                )
            if st.form_submit_button("Simpan ke Direktori", type="primary"):
                ok, msg = add_patient(user["id"], code, name, int(by), sex, contact, med)
                (st.success if ok else st.error)(msg)

    pats = list_patients(user["id"])
    if pats.empty:
        st.info("Direktori pasien masih kosong. Tambahkan pasien pertama melalui panel Registrasi Pasien Baru di atas.")
        return

    s1, s2 = st.columns([3, 1])
    with s1:
        q = st.text_input(
            "Cari pasien",
            placeholder="Ketik nama pasien atau nomor rekam medis...",
            label_visibility="collapsed",
        )
    with s2:
        st.markdown(
            f"<div style='text-align:right;padding-top:6px'><span class='status-chip'>TOTAL PASIEN: {len(pats)}</span></div>",
            unsafe_allow_html=True,
        )

    if q:
        mask = pats["name"].str.contains(q, case=False, na=False) | pats["code"].str.contains(q, case=False, na=False)
        pats = pats[mask]
        if pats.empty:
            st.warning(f"Tidak ditemukan pasien dengan kata kunci “{q}”.")
            return

    for _, p in pats.iterrows():
        with st.container(border=True):
            c1, c2, c3 = st.columns([3.2, 1.4, 1])
            usia = f"{datetime.now().year - int(p['birth_year'])} th" if pd.notna(p["birth_year"]) else "Usia —"
            ini = initials_of(p["name"])
            with c1:
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:12px'>"
                    f"<div class='clinician-avatar' style='width:34px;height:34px;border-radius:9px;font-size:.78rem'>{esc(ini)}</div>"
                    f"<div><span class='mono' style='font-size:.74rem;font-weight:600;color:var(--primary)'>{esc(p['code'])}</span> · "
                    f"<strong>{esc(p['name'])}</strong>"
                    f"<div class='det-sub'>{esc(usia)} · {esc(p['sex'] or '—')} · {esc(p['contact'] or 'Tanpa kontak')}</div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"<span class='det-sub'><strong>{int(p['n_exams'])}</strong> kunjungan<br>"
                    f"Terakhir: <span class='mono'>{esc(p['last_exam'] or '—')}</span></span>",
                    unsafe_allow_html=True,
                )
            with c3:
                if st.button("Rekam Kunjungan", key=f"pat_{p['id']}", width="stretch"):
                    st.session_state.active_patient = None if st.session_state.active_patient == p["id"] else p["id"]
                    st.rerun()

            if st.session_state.active_patient == p["id"]:
                st.markdown("---")
                if p["med_history"]:
                    st.markdown(
                        f"<div class='patient-strip'><div><strong>Catatan Riwayat Sistemik & Alergi:</strong> {esc(p['med_history'])}</div></div>",
                        unsafe_allow_html=True,
                    )
                hist = load_exams(user["id"], p["id"])
                if hist.empty:
                    st.caption("Belum ada riwayat pemeriksaan tercatat untuk pasien ini.")
                else:
                    for _, e in hist.iterrows():
                        h1, h2 = st.columns([4, 1])
                        with h1:
                            st.markdown(
                                f"<div class='det-row'><div><div class='det-name'><span class='mono'>{esc(e['exam_date'])}</span> — "
                                f"{esc(e['labels'] or 'Tidak ada anomali')}</div>"
                                f"<div class='det-sub'>{esc(e['file_name'] or '—')} · VAS {int(e['s_severity'] or 0)}/10</div></div>"
                                f"{pill(e['urgency'] or 'Rendah', urgency_tone(e['urgency']))}</div>",
                                unsafe_allow_html=True,
                            )
                        with h2:
                            if st.button("Buka Detail", key=f"phist_{e['id']}", width="stretch"):
                                st.session_state.open_exam = e["id"]
                                st.session_state.page = "Rekam_medis"
                                st.rerun()

                d1, d2, _ = st.columns([1, 1, 2.2])
                with d1:
                    if st.button("Sunting Identitas", key=f"edit_{p['id']}", width="stretch"):
                        st.session_state[f"editing_{p['id']}"] = not st.session_state.get(f"editing_{p['id']}", False)
                        st.rerun()
                with d2:
                    if st.button("Hapus Pasien", key=f"del_{p['id']}", width="stretch"):
                        st.session_state[f"confirm_del_{p['id']}"] = True
                        st.rerun()

                if st.session_state.get(f"confirm_del_{p['id']}"):
                    st.warning(f"Hapus profil {p['name']}? Arsip pemeriksaan yang sudah tersimpan tetap dipertahankan.")
                    y, n = st.columns(2)
                    with y:
                        if st.button("Konfirmasi Hapus", key=f"yes_{p['id']}", type="primary", width="stretch"):
                            delete_patient(user["id"], p["id"])
                            st.session_state[f"confirm_del_{p['id']}"] = False
                            st.rerun()
                    with n:
                        if st.button("Batal", key=f"no_{p['id']}", width="stretch"):
                            st.session_state[f"confirm_del_{p['id']}"] = False
                            st.rerun()

                if st.session_state.get(f"editing_{p['id']}"):
                    with st.form(f"form_edit_{p['id']}"):
                        n1 = st.text_input("Nama Lengkap", p["name"])
                        n2 = st.text_input("Kontak", p["contact"] or "")
                        n3 = st.text_area("Riwayat Medis", p["med_history"] or "")
                        if st.form_submit_button("Simpan Perubahan", type="primary"):
                            update_patient(user["id"], p["id"], name=n1, contact=n2, med_history=n3)
                            st.session_state[f"editing_{p['id']}"] = False
                            st.rerun()


# ============================================================
# 11. HALAMAN: REKAM MEDIS (EHR ARCHIVE)
# ============================================================
def page_records(user: dict) -> None:
    page_head("Arsip Rekam Medis", "Basis data seluruh pemeriksaan klinis, citra intraoral, vital, dan sintesis diagnostik.")

    exams = load_exams(user["id"])
    if exams.empty:
        st.info("Arsip rekam medis masih kosong. Jalankan sesi pertama di halaman Skrining Baru.")
        return

    if st.session_state.open_exam:
        render_exam_detail(user, st.session_state.open_exam)
        st.markdown("---")

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.4, 1, 1])
        with f1:
            all_labels = sorted({l.strip() for s in exams["labels"].dropna() for l in s.split(",") if l.strip()})
            picked = st.multiselect("Filter Kelas Patologi", all_labels, placeholder="Semua kelas")
        with f2:
            urg = st.multiselect("Tingkat Prioritas", ["Tinggi", "Sedang–Tinggi", "Sedang", "Rendah"], placeholder="Semua")
        with f3:
            min_conf = st.slider("Keyakinan Minimum (%)", 0, 100, 0, 5)

        g1, g2 = st.columns(2)
        dates = pd.to_datetime(exams["exam_date"], errors="coerce").dropna()
        with g1:
            rng = st.date_input(
                "Rentang Tanggal",
                value=(dates.min().date(), dates.max().date()) if not dates.empty else (),
            )
        with g2:
            q = st.text_input(
                "Pencarian Rekam Medis",
                placeholder="Cari nama pasien, No. RM, berkas, atau kata kunci sintesis...",
            )

    view = exams.copy()
    if picked:
        picked_set = set(picked)
        view = view[view["labels"].fillna("").apply(
            lambda s: bool(picked_set & {lbl.strip() for lbl in s.split(",") if lbl.strip()})
        )]
    if urg:
        view = view[view["urgency"].isin(urg)]
    if min_conf:
        view = view[pd.to_numeric(view["max_conf"], errors="coerce").fillna(0) >= min_conf / 100]
    if isinstance(rng, tuple) and len(rng) == 2:
        d = pd.to_datetime(view["exam_date"], errors="coerce")
        view = view[(d >= pd.to_datetime(rng[0])) & (d <= pd.to_datetime(rng[1]))]
    if q:
        blob = (
            view["patient_name"].fillna("") + " " + view["patient_code"].fillna("") + " "
            + view["file_name"].fillna("") + " " + view["synthesis"].fillna("") + " " + view["labels"].fillna("")
        )
        view = view[blob.str.contains(q, case=False, na=False)]

    st.caption(f"Menampilkan {len(view)} dari {len(exams)} rekaman pemeriksaan.")
    if view.empty:
        st.warning("Tidak ada rekaman yang memenuhi kriteria filter.")
        return

    table = view[
        ["exam_date", "patient_name", "patient_code", "labels", "max_conf", "urgency", "s_severity", "model_version", "file_name", "id"]
    ].copy()
    table.columns = ["Tanggal", "Pasien", "No. RM", "Temuan", "Keyakinan", "Prioritas", "VAS", "Model", "Berkas", "ID"]
    table["Keyakinan"] = pd.to_numeric(table["Keyakinan"], errors="coerce").fillna(0)

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Keyakinan": st.column_config.ProgressColumn("Keyakinan", min_value=0, max_value=1, format="%.2f"),
            "VAS": st.column_config.NumberColumn("VAS", format="%d/10"),
            "ID": st.column_config.TextColumn("ID", width="small"),
        },
    )

    with st.container(border=True):
        st.markdown("### Buka Lembar Pemeriksaan Lengkap")
        o1, o2 = st.columns([3.2, 1])
        with o1:
            labels = {
                f"{r['exam_date']} · {r['patient_name'] or 'Tanpa identitas'} · {r['labels'] or 'Normal'}"
                f" · [{r['id'][:8].upper()}]": r["id"]
                for _, r in view.head(60).iterrows()
            }
            sel = st.selectbox("Pilih pemeriksaan", list(labels.keys()), label_visibility="collapsed")
        with o2:
            if st.button("Buka Lembar Klinis", type="primary", width="stretch"):
                st.session_state.open_exam = labels[sel]
                st.rerun()

    st.markdown("### Ekspor Data Klinis")
    e1, e2, e3 = st.columns(3)
    export = view.drop(columns=["user_id"], errors="ignore")
    with e1:
        st.download_button(
            "Ekspor Tabel CSV",
            export.to_csv(index=False).encode("utf-8"),
            file_name=f"mammouth_rekam_{user['username']}.csv",
            mime="text/csv",
            width="stretch",
        )
    with e2:
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                export.to_excel(w, index=False, sheet_name="Pemeriksaan")
            st.download_button(
                "Ekspor Excel (.xlsx)",
                buf.getvalue(),
                file_name=f"mammouth_rekam_{user['username']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        except Exception:
            st.button("Excel butuh openpyxl", disabled=True, width="stretch")
    with e3:
        st.download_button(
            "Arsip Lengkap + Citra (ZIP)",
            build_export_zip(user["id"]),
            file_name=f"mammouth_arsip_{user['username']}.zip",
            mime="application/zip",
            width="stretch",
        )


def render_exam_detail(user: dict, exam_id: str) -> None:
    exam = get_exam(user["id"], exam_id)
    if exam is None:
        st.session_state.open_exam = None
        st.warning("Rekam pemeriksaan tidak ditemukan pada akun ini.")
        return

    with st.container(border=True):
        h1, h2 = st.columns([3.2, 1])
        with h1:
            rm_tag = (
                f"<span class='mono' style='font-size:.78rem;color:var(--primary)'>[{esc(exam['patient_code'])}]</span> "
                if exam.get("patient_code") else ""
            )
            st.markdown(
                f"<span class='mono' style='font-size:.74rem;color:var(--muted)'>EHR-RECORD · {esc(exam_id[:8].upper())}</span>"
                f"<h3 style='margin:2px 0 0 0'>{rm_tag}{esc(exam.get('patient_name') or 'Pasien Tanpa Identitas')}</h3>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Tanggal: {exam['exam_date']} · Berkas: {exam.get('file_name') or '—'} · "
                f"Arsitektur: {exam.get('model_version') or '—'}"
            )
        with h2:
            st.markdown(
                f"<div style='text-align:right;padding-bottom:6px'>"
                f"{pill(exam.get('urgency') or 'Rendah', urgency_tone(exam.get('urgency')))}</div>",
                unsafe_allow_html=True,
            )
            if st.button("Tutup Lembar", key="close_detail", width="stretch"):
                st.session_state.open_exam = None
                st.rerun()

        if exam.get("is_demo"):
            st.warning("Rekam pemeriksaan ini dibuat dalam mode simulasi (demo).")

        age_years = None
        if pd.notna(exam.get("birth_year")):
            try:
                age_years = max(0, datetime.now().year - int(exam["birth_year"]))
            except (TypeError, ValueError):
                age_years = None

        has_vitals = any(
            exam.get(k) for k in ("bp_systolic", "bp_diastolic", "pulse_rate", "resp_rate", "weight_kg", "height_cm", "bmi")
        )
        if has_vitals:
            st.markdown("**Tanda-Tanda Vital**")
            cat, tone = bmi_category(exam.get("bmi"), age_years)
            bmi_txt = f"{exam['bmi']:.1f}" if exam.get("bmi") else "—"
            unit = "<span style='font-size:.68rem;font-weight:500;color:var(--muted)'>{}</span>"
            st.markdown(
                "<div class='vital-grid'>"
                f"<div class='vital-cell'><p class='vlabel'>Tekanan Darah</p>"
                f"<p class='vvalue'>{exam.get('bp_systolic') or '—'}/{exam.get('bp_diastolic') or '—'} {unit.format('mmHg')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Nadi</p>"
                f"<p class='vvalue'>{exam.get('pulse_rate') or '—'} {unit.format('bpm')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Respirasi</p>"
                f"<p class='vvalue'>{exam.get('resp_rate') or '—'} {unit.format('x/mnt')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Berat Badan</p>"
                f"<p class='vvalue'>{exam.get('weight_kg') or '—'} {unit.format('kg')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Tinggi Badan</p>"
                f"<p class='vvalue'>{exam.get('height_cm') or '—'} {unit.format('cm')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Indeks Massa Tubuh</p>"
                f"<p class='vvalue'>{bmi_txt} {pill(cat, tone)}</p></div>"
                "</div>",
                unsafe_allow_html=True,
            )

        i1, i2 = st.columns(2, gap="large")
        with i1:
            annot = load_stored(exam.get("annot_path"))
            orig = load_stored(exam.get("image_path"))
            if annot or orig:
                t1, t2 = st.tabs(["Citra Beranotasi (PACS)", "Citra Asli"])
                with t1:
                    show_image(annot or orig, "")
                with t2:
                    show_image(orig or annot, "")
            else:
                st.caption("Citra tidak tersimpan pada rekaman ini.")
        with i2:
            st.markdown("**Temuan Patologi**")
            if exam["detections"]:
                for d in exam["detections"]:
                    info = LESION_INFO.get(d["label"].lower(), {})
                    pct = d["confidence"] * 100
                    st.markdown(
                        f"<div class='det-row'><div><div class='det-name'>{esc(info.get('nama_klinis', d['label']))}</div>"
                        f"<div class='det-sub'>{esc(info.get('awam', ''))}</div></div>"
                        f"<div style='text-align:right'><div class='meter'><span style='width:{pct:.0f}%'></span></div>"
                        f"<div class='det-sub mono'>{pct:.1f}%</div></div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Tidak ada anomali visual terdeteksi.")

            st.markdown("**Anamnesis OLD CARTS**")
            olds = [
                ("Onset", "o_onset"), ("Lokasi", "l_location"), ("Durasi", "d_duration"),
                ("Karakter", "c_character"), ("Memperberat", "a_aggravating"),
                ("Meredakan", "r_relieving"), ("Waktu", "t_timing"),
            ]
            st.markdown(
                "".join(
                    f"<div class='det-row'><span class='det-sub'>{esc(lab)}</span>"
                    f"<span class='det-name' style='font-weight:500'>{esc(exam.get(k) or '—')}</span></div>"
                    for lab, k in olds
                )
                + f"<div class='det-row'><span class='det-sub'>Skala Nyeri (VAS)</span>"
                f"<span class='det-name mono'>{int(exam.get('s_severity', 0) or 0)}/10</span></div>",
                unsafe_allow_html=True,
            )

        tone = urgency_tone(exam.get("urgency"))
        cls = {"high": "u-tinggi", "med": "u-sedang", "low": "u-rendah"}.get(tone, "")
        provider_badge = "GROQ DUAL-AGENT CDSS" if exam.get("ai_provider") == "groq" else "CLINICAL RULE PROTOCOL"
        st.markdown(
            f"<div class='verdict {cls}'>"
            f"<div class='v-head'><p class='title'>Sintesis Klinis</p>{pill(provider_badge, 'info')}</div>"
            f"<p class='body'>{exam.get('synthesis') or '—'}</p></div>",
            unsafe_allow_html=True,
        )

        if exam.get("agent1_json"):
            with st.expander("Jejak Penalaran Kecerdasan 1 (Anamnesis)"):
                st.write(exam["agent1_json"])

        with st.form(f"note_{exam_id}"):
            note = st.text_area(
                "Catatan Objektif & Rencana Terapi Dokter",
                exam.get("clinician_note") or "",
                placeholder="Tambahkan hasil pemeriksaan klinis langsung, diagnosis kerja, atau rujukan spesialis.",
            )
            if st.form_submit_button("Simpan Catatan Klinis", type="primary"):
                with closing(get_conn()) as conn:
                    conn.execute(
                        "UPDATE exams SET clinician_note=? WHERE id=? AND user_id=?",
                        (note.strip(), exam_id, user["id"]),
                    )
                    conn.commit()
                st.success("Catatan klinis diperbarui.")
                st.rerun()

        a1, a2 = st.columns(2)
        with a1:
            st.download_button(
                "Unduh Laporan Klinis (HTML)",
                build_report_html(exam, user["full_name"], user.get("institution") or ""),
                file_name=f"laporan_klinis_{exam_id[:8]}.html",
                mime="text/html",
                key=f"dl_{exam_id}",
                width="stretch",
            )
        with a2:
            if st.button("Hapus Rekam Pemeriksaan", key=f"delx_{exam_id}", width="stretch"):
                st.session_state[f"confirm_exam_{exam_id}"] = True
                st.rerun()

        if st.session_state.get(f"confirm_exam_{exam_id}"):
            st.warning("Rekam pemeriksaan beserta arsip citranya akan dihapus permanen.")
            y, n = st.columns(2)
            with y:
                if st.button("Ya, Hapus Permanen", key=f"yesx_{exam_id}", type="primary", width="stretch"):
                    delete_exam(user["id"], exam_id)
                    st.session_state[f"confirm_exam_{exam_id}"] = False
                    st.session_state.open_exam = None
                    st.rerun()
            with n:
                if st.button("Batal", key=f"nox_{exam_id}", width="stretch"):
                    st.session_state[f"confirm_exam_{exam_id}"] = False
                    st.rerun()


# ============================================================
# 12. HALAMAN: ANALITIK KLINIS
# ============================================================
def page_analytics(user: dict) -> None:
    page_head("Analitik Epidemiologi & Mutu", "Distribusi prevalensi lesi dan performa keyakinan deteksi pada unit Anda.")

    exams = load_exams(user["id"])
    dets = load_detections(user["id"])
    if exams.empty:
        st.info("Analitik akan tersedia setelah terdapat rekaman pemeriksaan tersimpan.")
        return

    primary = THEMES[st.session_state.theme]["primary"]

    hide_demo = st.toggle("Kecualikan rekaman mode simulasi (demo)", value=True)
    if hide_demo:
        exams = exams[exams["is_demo"] == 0]
        dets = dets[dets["is_demo"] == 0]
        if exams.empty:
            st.info("Seluruh data pada akun ini berasal dari mode simulasi.")
            return

    c1, c2, c3, c4 = st.columns(4)
    positive = exams[exams["n_detections"] > 0]
    with c1:
        kpi("Total Citra Dianalisis", f"{len(exams)}", "Rekam klinis valid", "text", "clipboard", "blue", "Volume pemeriksaan")
    with c2:
        rate = len(positive) / len(exams) * 100 if len(exams) else 0
        kpi("Prevalensi Temuan Positif", f"{rate:.0f}%", f"{len(positive)} dari {len(exams)} citra", "text", "activity", "teal", "Rasio deteksi")
    with c3:
        kpi(
            "Akumulasi Deteksi Lesi",
            f"{len(dets)}",
            f"{len(dets)/len(exams):.1f} lesi per citra" if len(exams) else "",
            "text",
            "users",
            "green",
            "Total bounding-box",
        )
    with c4:
        kpi(
            "Rerata Skor Nyeri (VAS)",
            f"{pd.to_numeric(exams['s_severity'], errors='coerce').fillna(0).mean():.1f}/10",
            "Skala nyeri pasien",
            "text",
            "alert",
            "amber",
            "Keluhan subjektif",
        )

    g1, g2 = st.columns(2, gap="large")

    with g1:
        with st.container(border=True):
            st.markdown("### Prevalensi Berdasarkan Kelas Lesi")
            if dets.empty:
                st.caption("Belum ada deteksi positif.")
            elif alt is not None:
                vc = dets["label"].value_counts().reset_index()
                vc.columns = ["Kelas", "Jumlah"]
                st.altair_chart(
                    alt.Chart(vc)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        x=alt.X("Jumlah:Q", title=None),
                        y=alt.Y("Kelas:N", sort="-x", title=None),
                        color=alt.value(primary),
                        tooltip=["Kelas", "Jumlah"],
                    )
                    .properties(height=max(210, 34 * len(vc))),
                    width="stretch",
                )
            else:
                st.bar_chart(dets["label"].value_counts())

    with g2:
        with st.container(border=True):
            st.markdown("### Sebaran Confidence Score per Kelas")
            if dets.empty:
                st.caption("Belum ada deteksi positif.")
            elif alt is not None:
                st.altair_chart(
                    alt.Chart(dets)
                    .mark_boxplot(extent="min-max", color=primary)
                    .encode(
                        x=alt.X("confidence:Q", title="Keyakinan Model", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("label:N", title=None),
                    )
                    .properties(height=max(210, 34 * dets["label"].nunique())),
                    width="stretch",
                )
            else:
                st.dataframe(dets.groupby("label")["confidence"].describe(), width="stretch")


# ============================================================
# 13. HALAMAN: ENSIKLOPEDIA (FORMULARIUM LESI)
# ============================================================
def page_encyclopedia() -> None:
    page_head(
        "Formularium & Ensiklopedia Lesi (PPK IPM 2020)",
        f"23 kelas aktif model, 24 entri lengkap & katalog 123 penyakit dari {PPK_IPM_SOURCE['sitasi_singkat']}.",
    )

    with st.expander("Sumber Sitasi Resmi", expanded=False):
        st.markdown(f"**{PPK_IPM_SOURCE['sitasi_lengkap']}**")
        st.caption(
            f"Penyusun: {PPK_IPM_SOURCE['penyusun']} · Penerbit: {PPK_IPM_SOURCE['penerbit']} · "
            f"Cetakan: {PPK_IPM_SOURCE['cetakan']} · Jumlah Penyakit Daftar Isi: {PPK_IPM_SOURCE['jumlah_penyakit_daftar_isi']}"
        )

    tab_aktif, tab_toc, tab_legacy = st.tabs([
        f"23 Kelas Aktif Model ({len(ACTIVE_CLASSES)})",
        f"Katalog PPK IPM 2020 ({len(PPK_TOC_INDEX)} Penyakit)",
        f"Kelas Legacy ({len(LEGACY_LABELS)})",
    ])

    with tab_aktif:
        c1, c2 = st.columns([2.2, 1])
        with c1:
            q = st.text_input("Cari kelas aktif", placeholder="Cari nama klinis, kode label, ICD-10, atau gejala...", key="enc_q_aktif", label_visibility="collapsed")
        with c2:
            lvl = st.selectbox("Filter Prioritas", ["Semua", "Rendah", "Sedang", "Sedang–Tinggi", "Tinggi"], key="enc_lvl_aktif", label_visibility="collapsed")

        items = []
        for lbl in ACTIVE_CLASSES:
            info = CLASSIFICATION_REGISTRY[lbl]
            blob = " ".join(str(v) for v in info.values()) + " " + lbl
            if q and q.lower() not in blob.lower():
                continue
            if lvl != "Semua" and info.get("urgensi") != lvl:
                continue
            items.append((lbl, info))

        if not items:
            st.warning("Tidak ada kelas aktif yang cocok dengan pencarian.")
        else:
            for i in range(0, len(items), 2):
                cols = st.columns(2, gap="large")
                for col, (lbl, info) in zip(cols, items[i : i + 2]):
                    with col, st.container(border=True):
                        a, b = st.columns([3, 1])
                        with a:
                            st.markdown(
                                f"<span class='mono' style='font-size:.72rem;color:var(--primary)'>CLASS: {esc(lbl)} · {esc(info.get('kategori',''))}</span>"
                                f"<h4 style='margin:2px 0 2px 0'>{esc(info['nama_klinis'])}</h4>",
                                unsafe_allow_html=True,
                            )
                        with b:
                            st.markdown(
                                f"<div style='text-align:right;padding-top:4px'>{pill(info['urgensi'], urgency_tone(info['urgensi']))}</div>",
                                unsafe_allow_html=True,
                            )
                        st.write(info["deskripsi"])
                        st.markdown(f"**Protokol Tatalaksana:** {info['tatalaksana']}")
                        st.caption(format_citation_line(info))
                        with st.expander("Detail Klinis, Diagnosis Banding & Red Flags"):
                            st.markdown(f"**Etiologi / Patofisiologi:** {info['etiologi']}")
                            st.markdown(f"**Diagnosis Banding:** {info['banding']}")
                            st.markdown(f"**Tanda Bahaya (Red Flag):** {info['red_flag']}")

    with tab_toc:
        q_toc = st.text_input("Cari penyakit di PPK IPM 2020", placeholder="Ketik nomor, nama penyakit, atau halaman...", key="enc_q_toc")
        toc_rows = []
        for no_ppk, title, hal in PPK_TOC_INDEX:
            if q_toc and q_toc.lower() not in f"{no_ppk} {title} {hal}".lower():
                continue
            has_full = any(v.get("no_ppk") == no_ppk for v in PPK_FULL_ENTRIES.values())
            toc_rows.append({"No": no_ppk, "Penyakit (PPK IPM 2020)": title, "Hal.": hal, "Status Entri": "Lengkap" if has_full else "Daftar Isi"})
        if toc_rows:
            st.dataframe(pd.DataFrame(toc_rows), width="stretch", hide_index=True)
        else:
            st.info("Tidak ada entri katalog yang cocok.")

    with tab_legacy:
        st.caption("Kelas lama (v1) tetap disimpan untuk menjaga kompatibilitas tampilan rekam medis historis di SQLite.")
        for i in range(0, len(LEGACY_LABELS), 2):
            cols = st.columns(2, gap="large")
            for col, lbl in zip(cols, LEGACY_LABELS[i : i + 2]):
                info = LEGACY_LESION_INFO.get(lbl, {})
                with col, st.container(border=True):
                    st.markdown(f"**{info.get('nama_klinis', lbl)}** (`{lbl}`)")
                    st.write(info.get("deskripsi", ""))
                    st.caption(f"Tatalaksana: {info.get('tatalaksana', '-')}")


# ============================================================
# 14. HALAMAN: PENGATURAN SISTEM
# ============================================================
def page_settings(user: dict, weights: Optional[Path]) -> None:
    page_head("Pengaturan Workstation", "Konfigurasi kredensial klinisi, diagnostik mesin AI/CV, dan cadangan arsip.")

    t_prof, t_sec, t_model, t_data, t_about = st.tabs(
        ["Profil Klinisi", "Keamanan Akses", "Diagnostik Mesin AI", "Manajemen Arsip", "Tentang Sistem"]
    )

    with t_prof:
        with st.container(border=True):
            with st.form("form_profil"):
                c1, c2 = st.columns(2)
                with c1:
                    fn = st.text_input("Nama Lengkap & Gelar", user["full_name"])
                    rl = st.text_input("Peran / Jabatan Klinis", user.get("role") or "")
                with c2:
                    inst = st.text_input("Rumah Sakit / Klinik", user.get("institution") or "")
                    st.text_input("Username Sistem", user["username"], disabled=True)
                if st.form_submit_button("Simpan Profil", type="primary"):
                    update_profile(user["id"], fn, rl, inst)
                    updated = get_user(user["id"])
                    if updated:
                        st.session_state.user = dict(updated)
                    st.success("Profil klinisi diperbarui.")
                    st.rerun()

    with t_sec:
        with st.container(border=True):
            st.markdown("### Pembaruan Kata Sandi")
            with st.form("form_sandi"):
                old = st.text_input("Kata sandi saat ini", type="password")
                n1 = st.text_input("Kata sandi baru", type="password")
                n2 = st.text_input("Konfirmasi kata sandi baru", type="password")
                if st.form_submit_button("Perbarui Kata Sandi", type="primary"):
                    if n1 != n2:
                        st.error("Konfirmasi kata sandi baru tidak cocok.")
                    else:
                        ok, msg = change_password(user["id"], old, n1)
                        (st.success if ok else st.error)(msg)

    with t_model:
        with st.container(border=True):
            st.markdown("### Telemetri & Koneksi Groq CDSS")
            st.caption("Uji konektivitas antara deployment aplikasi dan layanan inferensi Groq AI untuk sintesis klinis.")

            if st.button("Jalankan Tes Koneksi Groq", key="test_groq_connection", width="stretch", type="primary"):
                with st.spinner("Memverifikasi endpoint Groq..."):
                    ok, msg = test_groq_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            gstate = _groq_state()
            diag = gstate["diagnostic"]
            diagnostic_rows = [
                ("Kredensial API Key", pill("TERBACA", "low") if GROQ_API_KEY else pill("TIDAK DITEMUKAN", "high")),
                ("Paket Groq SDK", pill("TERPASANG", "low") if Groq else pill("BELUM TERPASANG", "high")),
                ("Inisialisasi Client", pill("SIAP", "low") if MODEL_AI else pill("BELUM SIAP", "high")),
                (
                    "Status Koneksi Endpoint",
                    pill(diag.get("status", "Belum dites"), "low" if diag.get("status") == "BERHASIL" else "neutral"),
                ),
                ("Model LLM Aktif", f"<span class='mono'>{esc(GROQ_MODEL_NAME)}</span>"),
            ]
            st.markdown(
                "".join(
                    f"<div class='det-row'><span class='det-sub'>{esc(k)}</span>"
                    f"<span class='det-name'>{v}</span></div>"
                    for k, v in diagnostic_rows
                ),
                unsafe_allow_html=True,
            )

            if diag.get("status") == "KONEKSI GAGAL":
                st.info(
                    "API key terbaca, tetapi permintaan ke server Groq gagal. "
                    "Deteksi YOLO dan protokol fallback berbasis aturan tetap beroperasi normal."
                )
            elif diag.get("status") == "API OK, MODEL TIDAK TERSEDIA":
                st.warning("Koneksi ke Groq berhasil, namun model yang dikonfigurasi tidak tersedia untuk API key ini.")

            if GROQ_INIT_ERROR:
                st.caption(f"Log inisialisasi: {GROQ_INIT_ERROR}")
            if gstate.get("last_error"):
                st.caption(f"Log error terakhir: {gstate['last_error']}")

            st.markdown("### Status Mesin Computer Vision (ONNX)")
            local_rows = [
                ("Runtime Inferensi (ONNX)", pill("TERPASANG", "low") if ort else pill("BELUM TERPASANG", "high")),
                ("Arsitektur Aktif", f"<span class='mono'>{esc(st.session_state.model_version)}</span>"),
                ("Berkas Bobot", f"<span class='mono'>{esc(weights.name)}</span>" if weights else pill("TIDAK DITEMUKAN", "med")),
                ("Ambang Keyakinan (Conf)", f"<span class='mono'>{st.session_state.conf_thr:.2f}</span>"),
                ("Ambang IoU (NMS)", f"<span class='mono'>{st.session_state.iou_thr:.2f}</span>"),
            ]
            st.markdown(
                "".join(
                    f"<div class='det-row'><span class='det-sub'>{esc(k)}</span>"
                    f"<span class='det-name'>{v}</span></div>"
                    for k, v in local_rows
                ),
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("### Mode Simulasi (Demo)")
            demo = st.toggle("Aktifkan deteksi simulasi saat bobot model tidak tersedia", value=st.session_state.demo_mode)
            if demo != st.session_state.demo_mode:
                st.session_state.demo_mode = demo
                st.rerun()

    with t_data:
        exams = load_exams(user["id"])
        pats = list_patients(user["id"])
        folder = IMG_DIR / user["id"]
        size_mb = sum(f.stat().st_size for f in folder.glob("*")) / 1e6 if folder.exists() else 0

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Total Pemeriksaan", f"{len(exams)}", "Rekam tersimpan", "text", "clipboard", "blue", "Basis data")
        with c2:
            kpi("Direktori Pasien", f"{len(pats)}", "Identitas terdaftar", "text", "users", "teal", "Pasien")
        with c3:
            kpi("Kapasitas Citra", f"{size_mb:.1f} MB", str(folder), "text", "activity", "green", "Penyimpanan lokal")

        with st.container(border=True):
            st.markdown("### Cadangan & Ekspor Penuh")
            inc = st.toggle("Sertakan berkas citra intraoral dalam arsip ZIP", value=True)
            st.download_button(
                "Unduh Arsip Akun (ZIP)",
                build_export_zip(user["id"], inc),
                file_name=f"mammouth_arsip_{user['username']}.zip",
                mime="application/zip",
                type="primary",
            )

    with t_about:
        with st.container(border=True):
            st.markdown(f"### {APP_NAME} Clinical Workstation v{APP_VERSION}")
            st.write(
                "Platform pendukung keputusan klinis (CDSS) untuk skrining lesi rongga mulut berbasis computer vision "
                "dan sintesis anamnesis terstruktur."
            )


# ============================================================
# 15. ROUTER
# ============================================================
def main() -> None:
    if st.session_state.user is None:
        render_login()
        return

    user = st.session_state.user
    fresh = get_user(user["id"])
    if fresh is None:
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()
    user = dict(fresh)
    st.session_state.user = user

    weights = find_weights(st.session_state.model_version)
    model = load_model(st.session_state.model_version, str(weights) if weights else "")
    render_sidebar(user)
    render_workstation_bar(user, weights)

    page = st.session_state.page
    if page == "Ringkasan":
        page_overview(user, weights)
    elif page == "Skrining":
        page_screening(user, model, weights)
    elif page == "Pasien":
        page_patients(user)
    elif page in ("Rekam_medis", "Rekam medis"):
        page_records(user)
    elif page == "Analitik":
        page_analytics(user)
    elif page == "Ensiklopedia":
        page_encyclopedia()
    elif page == "Pengaturan":
        page_settings(user, weights)
    else:
        page_overview(user, weights)

    st.markdown(
        f"<hr><p style='font-size:.75rem;color:var(--muted);text-align:center'>"
        f"{APP_NAME} Clinical Workstation v{APP_VERSION} · Sumber referensi: {PPK_IPM_SOURCE['sitasi_singkat']} (ISBN {PPK_IPM_SOURCE['isbn']}) · Bukan pengganti diagnosis dokter gigi.</p>",
        unsafe_allow_html=True,
    )


main()
