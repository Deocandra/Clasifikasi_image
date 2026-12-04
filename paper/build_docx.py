"""
Skrip pembuat paper.docx berbasis langsung pada template resmi Jurnal ELTIKOM
(template-eltikom-rev-31-jan 2026.docx).
Jalankan: python build_docx.py
"""

import os
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ─── Jalur file ──────────────────────────────────────────────────────────────
OUT_DIR       = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR   = os.path.dirname(OUT_DIR)
TEMPLATE_FILE = os.path.join(PROJECT_DIR, "template-eltikom-rev-31-jan 2026.docx")
FIG_DIR       = os.path.join(OUT_DIR, "figures")
OUT_FILE      = os.path.join(OUT_DIR, "paper.docx")


def clear_body(doc):
    """Hapus seluruh paragraf & tabel bawaan template, pertahankan sectPr/styles/header."""
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("}sectPr"):
            body.remove(child)


def add_styled_para(doc, text="", style="Text", align=None, bold=None, italic=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if text:
        r = p.add_run(text)
        if bold is not None:
            r.bold = bold
        if italic is not None:
            r.italic = italic
    return p


def add_mixed_para(doc, parts, style="Text", align=None):
    """parts: list of (text, bold, italic) — None means inherit style."""
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    for text, bold, italic in parts:
        r = p.add_run(text)
        if bold is not None:
            r.bold = bold
        if italic is not None:
            r.italic = italic
    return p


def add_figure(doc, path, caption, width=Cm(11.0)):
    if os.path.exists(path):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=width)
    else:
        add_styled_para(doc, f"[GAMBAR: {os.path.basename(path)} tidak ditemukan]",
                        style="Normal", align=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
    pc = doc.add_paragraph(style="Figure Caption")
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.add_run(caption)


def add_table_eltikom(doc, caption_top, headers, rows, col_widths=None):
    # Label di atas tabel menggunakan style Table Title (8 pt)
    pt = doc.add_paragraph(style="Table Title")
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.add_run(caption_top)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = 1  # CENTER

    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.font.bold = True
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "D9E2F3")
        tcPr.append(shd)

    # Data rows
    for ri, row_data in enumerate(rows):
        for ci, val in enumerate(row_data):
            cell = table.rows[ri + 1].cells[ci]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 or len(headers) <= 3 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(8)

    if col_widths:
        for row in table.rows:
            for ci, w in enumerate(col_widths):
                row.cells[ci].width = w

    doc.add_paragraph(style="Normal")


# ─── Muat template resmi ELTIKOM ─────────────────────────────────────────────
doc = Document(TEMPLATE_FILE)
clear_body(doc)

# ─── Header metadata (mengikuti paragraf 00–13 template) ─────────────────────
add_styled_para(doc, "Vol. xx, No. yy, month year, page. ab-cd", style="Normal")
add_styled_para(doc, "ISSN 2598-3245 (Print), ISSN 2598-3288 (Online)", style="Normal")
add_styled_para(doc, "DOI", style="Normal")
add_styled_para(doc, "Available online at http://eltikom.poliban.ac.id", style="Normal")
add_styled_para(doc, "", style="Normal")

# ─── Judul (style: Title, uppercase, <= 15 kata) ─────────────────────────────
add_styled_para(
    doc,
    "KLASIFIKASI KERAPIAN RAK SEPATU MENGGUNAKAN EXTRA TREES CLASSIFIER "
    "BERBASIS EKSTRAKSI FITUR CITRA DIGITAL",
    style="Title",
)
add_styled_para(doc, "", style="Normal")

# ─── Penulis & Afiliasi (style: Author Name & Normal centered) ────────────────
add_mixed_para(
    doc,
    [
        ("[PERLU DIISI: Nama Penulis Pertama]", None, None),
        ("1*", None, None),
        (", [PERLU DIISI: Nama Penulis Kedua]", None, None),
        ("1", None, None),
        (", [PERLU DIISI: Nama Penulis Ketiga]", None, None),
        ("1", None, None),
    ],
    style="Author Name",
)
add_styled_para(
    doc,
    "1) [PERLU DIISI: Program Studi], [PERLU DIISI: Universitas/Institusi], [PERLU DIISI: Kota], Indonesia",
    style="Normal",
    align=WD_ALIGN_PARAGRAPH.CENTER,
)
add_styled_para(
    doc,
    "e-mail: [PERLU DIISI: penulis1@email.com], [PERLU DIISI: penulis2@email.com], [PERLU DIISI: penulis3@email.com]",
    style="Normal",
    align=WD_ALIGN_PARAGRAPH.CENTER,
)
add_styled_para(doc, "", style="Normal")
add_styled_para(
    doc,
    "Received: xx month year – Revised: xx month year – Accepted: xx month year",
    style="Normal",
    align=WD_ALIGN_PARAGRAPH.CENTER,
)
add_styled_para(doc, "", style="Normal")

# ─── Abstrak & Kata Kunci (style: Abstract & IndexTerms) ──────────────────────
add_styled_para(doc, "ABSTRACT", style="Abstract", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True)
add_mixed_para(
    doc,
    [
        ("Pemantauan kerapian penyimpanan sepatu di area kampus secara manual dinilai tidak "
         "efisien dan tidak konsisten. Penelitian ini mengusulkan sistem klasifikasi citra "
         "otomatis berbasis ", None, None),
        ("handcrafted feature extraction", None, True),
        (" dan ", None, None),
        ("machine learning", None, True),
        (" untuk membedakan kondisi rak sepatu yang rapi dan berantakan. Dataset terdiri "
         "atas 184 citra unik yang dikumpulkan di lingkungan kampus melalui deduplikasi "
         "SHA-256 (93 citra berantakan, 91 citra rapi). Setiap citra diubah ukurannya "
         "menjadi 256×256 piksel, dikonversi ke format ", None, None),
        ("grayscale", None, True),
        (", dan dinormalisasi sebelum diekstraksi menjadi 42 vektor fitur dari tujuh "
         "kelompok: ", None, None),
        ("Canny edge", None, True),
        (" (3 fitur), ", None, None),
        ("Gray Level Co-occurrence Matrix", None, True),
        (" (GLCM, 6 fitur), statistik warna RGB (9 fitur), statistik warna HSV "
         "(6 fitur), ", None, None),
        ("Local Binary Pattern", None, True),
        (" (LBP, 10 fitur), tata letak spasial (4 fitur), serta garis ", None, None),
        ("Hough", None, True),
        (" dan kontur geometris (4 fitur). Algoritma ", None, None),
        ("Extra Trees Classifier", None, True),
        (" dipilih karena kemampuannya dalam menangani fitur berdimensi tinggi dengan "
         "varians rendah. Pencarian ", None, None),
        ("hyperparameter", None, True),
        (" optimal dilakukan menggunakan ", None, None),
        ("GridSearchCV", None, True),
        (" dalam kerangka ", None, None),
        ("nested 5-fold stratified cross-validation", None, True),
        (". Hasil evaluasi menunjukkan akurasi ", None, None),
        ("out-of-fold", None, True),
        (" sebesar 80,43%, ", None, None),
        ("precision", None, True),
        (" makro 80,50%, ", None, None),
        ("recall", None, True),
        (" makro 80,41%, ", None, None),
        ("F1-score", None, True),
        (" makro 80,41%, dan ", None, None),
        ("ROC-AUC", None, True),
        (" 87,67%. Fitur ", None, None),
        ("Local Binary Pattern", None, True),
        (" (lbp_3) dan rerata komponen ", None, None),
        ("hue", None, True),
        (" (mean_h) memberikan kontribusi kepentingan tertinggi. Sistem ini "
         "diimplementasikan sebagai aplikasi web interaktif berbasis ", None, None),
        ("Streamlit", None, True),
        (" dan berpotensi dikembangkan sebagai solusi pemantauan kerapian secara "
         "otomatis di lingkungan publik.", None, None),
    ],
    style="Abstract",
)
add_styled_para(doc, "", style="Normal")
add_mixed_para(
    doc,
    [
        ("Keywords: ", True, None),
        ("ekstraksi fitur citra, Extra Trees Classifier, klasifikasi citra, Local Binary Pattern, machine learning", False, True),
    ],
    style="IndexTerms",
)
add_styled_para(doc, "", style="Normal")

# ─── I. PENDAHULUAN (Heading 1 otomatis memberi nomor I.) ────────────────────
add_styled_para(doc, "Pendahuluan", style="Heading 1")

add_mixed_para(
    doc,
    [
        ("Pemantauan kerapian penyimpanan barang di lingkungan publik, khususnya rak sepatu di area "
         "kampus, merupakan tantangan yang umumnya diselesaikan secara manual oleh petugas kebersihan "
         "atau staf keamanan. Proses pemantauan manual ini tidak efisien, tidak konsisten, dan tidak "
         "mampu berjalan secara ", None, None),
        ("real-time", None, True),
        (". Kemajuan pesat dalam bidang ", None, None),
        ("computer vision", None, True),
        (" dan ", None, None),
        ("machine learning", None, True),
        (" membuka peluang untuk mengotomatiskan proses tersebut melalui analisis citra digital.", None, None),
    ],
    style="Text",
)

add_mixed_para(
    doc,
    [
        ("Klasifikasi citra (", None, None),
        ("image classification", None, True),
        (") merupakan salah satu tugas utama dalam ", None, None),
        ("computer vision", None, True),
        (" yang bertujuan untuk menetapkan label kategori pada suatu citra berdasarkan konten "
         "visualnya [8][9][10]. Berbagai pendekatan telah dikembangkan, mulai dari ", None, None),
        ("handcrafted feature extraction", None, True),
        (" yang mengandalkan pengetahuan domain, hingga pendekatan berbasis ", None, None),
        ("deep learning", None, True),
        (" yang mengekstraksi fitur secara otomatis [8][9]. Meskipun ", None, None),
        ("deep learning", None, True),
        (" telah menunjukkan performa tinggi pada dataset berukuran besar [9][10], "
         "pendekatan berbasis fitur tradisional tetap relevan dan lebih mudah "
         "diinterpretasikan (", None, None),
        ("interpretable", None, True),
        (") pada dataset berukuran kecil hingga menengah [11].", None, None),
    ],
    style="Text",
)

add_styled_para(
    doc,
    "Penelitian ini berfokus pada masalah klasifikasi kondisi rak sepatu—apakah tersusun rapi atau "
    "berantakan—menggunakan citra yang diambil di lingkungan kampus. Permasalahan utama yang dihadapi "
    "meliputi: (1) variasi pencahayaan dan sudut pengambilan gambar yang tidak terkontrol, "
    "(2) kesamaan tekstur antara sepatu yang berdekatan, dan (3) keterbatasan jumlah data yang tersedia.",
    style="Text",
)

add_mixed_para(
    doc,
    [
        ("Tujuan penelitian ini adalah: (1) membangun ", None, None),
        ("pipeline", None, True),
        (" ekstraksi fitur citra yang komprehensif, (2) melatih dan mengevaluasi model ", None, None),
        ("Extra Trees Classifier", None, True),
        (" [2] dengan ", None, None),
        ("nested cross-validation", None, True),
        (", dan (3) mengidentifikasi fitur yang paling berpengaruh dalam membedakan kondisi rapi dan "
         "berantakan. Sisa paper ini disusun sebagai berikut: Bagian II menguraikan metode penelitian "
         "(dataset, pra-pemrosesan, ekstraksi fitur, algoritma, dan metrik evaluasi), Bagian III "
         "menyajikan hasil dan pembahasan, dan Bagian IV memuat kesimpulan serta saran pengembangan.", None, None),
    ],
    style="Text",
)

# ─── II. METODE PENELITIAN (Heading 1 -> II.) ────────────────────────────────
add_styled_para(doc, "Metode Penelitian", style="Heading 1")

add_styled_para(doc, "Dataset", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Dataset yang digunakan dalam penelitian ini terdiri atas 184 citra unik yang dikumpulkan "
         "langsung di lingkungan kampus. Citra dibagi menjadi dua kelas: ", None, None),
        ("berantakan", None, True),
        (" sebanyak 93 citra dan ", None, None),
        ("rapi", None, True),
        (" sebanyak 91 citra. Distribusi kelas tergolong seimbang dengan rasio 50.54% berbanding "
         "49.46%. Sebelum digunakan, seluruh citra diverifikasi menggunakan sidik jari kriptografi "
         "SHA-256 untuk mendeteksi dan menghapus 204 citra duplikat dari kumpulan data mentah "
         "(lihat Table 1).", None, None),
    ],
    style="Text",
)

add_table_eltikom(
    doc,
    "Table 1. Distribusi dataset citra rak sepatu.",
    ["Kelas", "Jumlah Citra", "Proporsi (%)"],
    [
        ["Berantakan", "93", "50.54%"],
        ["Rapi", "91", "49.46%"],
        ["Total", "184", "100.00%"],
    ],
    col_widths=[Cm(5.0), Cm(4.0), Cm(4.0)],
)

add_styled_para(doc, "Pra-pemrosesan Citra", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Setiap citra menjalani tahapan pra-pemrosesan berikut: (1) pembacaan citra menggunakan "
         "numpy.fromfile() dan cv2.imdecode() untuk kompatibilitas jalur berkas Windows; "
         "(2) pengubahan ukuran (", None, None),
        ("resize", None, True),
        (") menjadi 256×256 piksel menggunakan interpolasi INTER_AREA; (3) konversi ke ", None, None),
        ("grayscale", None, True),
        (" menggunakan cv2.cvtColor() dengan kode COLOR_BGR2GRAY; dan (4) normalisasi intensitas "
         "piksel ke rentang [0, 1] dengan membagi nilai piksel dengan 255.0.", None, None),
    ],
    style="Text",
)

add_styled_para(doc, "Ekstraksi Fitur", style="Heading 2")
add_styled_para(
    doc,
    "Dari setiap citra diekstraksi 42 fitur yang dikelompokkan menjadi tujuh kelompok seperti "
    "ditampilkan pada Table 2.",
    style="Text",
)

add_table_eltikom(
    doc,
    "Table 2. Kelompok fitur citra dan jumlah dimensinya.",
    ["No.", "Kelompok Fitur", "Nama Fitur", "Jumlah"],
    [
        ["1", "Canny Edge", "edge_density, edge_mean, edge_std", "3"],
        ["2", "GLCM", "contrast, dissimilarity, homogeneity, energy, correlation, entropy", "6"],
        ["3", "Statistik Warna RGB", "mean_r/g/b, std_r/g/b, skew_r/g/b", "9"],
        ["4", "Statistik Warna HSV", "mean_h/s/v, std_h/s/v", "6"],
        ["5", "Local Binary Pattern (LBP)", "lbp_0 s.d. lbp_9 (P=8, R=1, uniform)", "10"],
        ["6", "Tata Letak Spasial", "spatial_band_top/mid/bot_density, spatial_band_density_std", "4"],
        ["7", "Garis Hough & Kontur", "hough_line_count, hough_line_angle_std, contour_count, contour_max_area", "4"],
        ["", "Total", "", "42"],
    ],
    col_widths=[Cm(1.0), Cm(4.2), Cm(8.3), Cm(1.8)],
)

add_mixed_para(
    doc,
    [
        ("Deteksi tepi ", None, None),
        ("Canny", None, True),
        (" [5] diterapkan pada citra ", None, None),
        ("grayscale", None, True),
        (" dengan ambang batas bawah 50 dan atas 150. Matriks GLCM [4] dihitung pada jarak 1 piksel "
         "dan sudut 0° untuk menghasilkan enam statistik tekstur. Operator ", None, None),
        ("Local Binary Pattern", None, True),
        (" (LBP) [3] dihitung dengan parameter P = 8 titik sampel, radius R = 1, dan metode ", None, None),
        ("uniform", None, True),
        (" sebagaimana dirumuskan pada (1):", None, None),
    ],
    style="Text",
)

add_styled_para(
    doc,
    "LBP_{P,R}(x_c, y_c) = Σ_{p=0}^{P-1} s(g_p – g_c) · 2^p        (1)",
    style="Equation",
)

add_styled_para(
    doc,
    "di mana g_c adalah intensitas piksel pusat, g_p adalah intensitas piksel tetangga ke-p, "
    "dan s(x) = 1 jika x ≥ 0 atau 0 jika x < 0. Selain itu, tata letak spasial membagi citra "
    "menjadi tiga pita horizontal (atas, tengah, bawah) untuk mengukur kepadatan tepi, sedangkan "
    "transformasi Hough probabilistik [6] dan deteksi kontur mengekstraksi fitur geometris.",
    style="Text",
)

add_styled_para(doc, "Algoritma Extra Trees Classifier", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Extra Trees", None, True),
        (" (", None, None),
        ("Extremely Randomized Trees", None, True),
        (") [2] merupakan metode ", None, None),
        ("ensemble", None, True),
        (" berbasis pohon keputusan yang mengembangkan konsep ", None, None),
        ("Random Forest", None, True),
        (" [7]. Berbeda dengan Random Forest, Extra Trees memilih titik pemisah (", None, None),
        ("split point", None, True),
        (") secara acak dan menggunakan seluruh data latih tanpa ", None, None),
        ("bootstrap sampling", None, True),
        (". Kriteria pemisahan yang digunakan adalah entropi informasi pada (2):", None, None),
    ],
    style="Text",
)

add_styled_para(
    doc,
    "H(S) = – Σ_{k=1}^{K} p_k log_2(p_k)        (2)",
    style="Equation",
)

add_styled_para(doc, "Skema Validasi dan Pencarian Hyperparameter", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Evaluasi dilakukan menggunakan skema ", None, None),
        ("nested 5-fold stratified cross-validation", None, True),
        (" dengan ", None, None),
        ("GridSearchCV", None, True),
        (" 5-", None, None),
        ("fold", None, True),
        (" pada lingkaran dalam (dioptimasi terhadap ", None, None),
        ("F1-score", None, True),
        (" makro). Ruang pencarian ", None, None),
        ("hyperparameter", None, True),
        (" disajikan pada Table 3, sedangkan konfigurasi terbaik per ", None, None),
        ("fold", None, True),
        (" dan model final (dilatih pada 100% data menggunakan Scikit-learn [1]) tercantum pada Table 4.", None, None),
    ],
    style="Text",
)

add_table_eltikom(
    doc,
    "Table 3. Ruang pencarian hyperparameter ExtraTreesClassifier.",
    ["Hyperparameter", "Nilai yang Dicoba"],
    [
        ["n_estimators", "{250, 300}"],
        ["criterion", "{entropy}"],
        ["max_features", "{0.22, 0.25}"],
        ["min_samples_split", "{2}"],
        ["min_samples_leaf", "{1}"],
    ],
    col_widths=[Cm(6.0), Cm(6.0)],
)

add_table_eltikom(
    doc,
    "Table 4. Hyperparameter terbaik per fold dan model final.",
    ["Fold", "n_estimators", "criterion", "max_features", "min_samples_split", "min_samples_leaf"],
    [
        ["1", "250", "entropy", "0.22", "2", "1"],
        ["2", "250", "entropy", "0.25", "2", "1"],
        ["3", "300", "entropy", "0.25", "2", "1"],
        ["4", "300", "entropy", "0.22", "2", "1"],
        ["5", "300", "entropy", "0.22", "2", "1"],
        ["Final (all data)", "250", "entropy", "0.25", "2", "1"],
    ],
    col_widths=[Cm(3.0), Cm(2.5), Cm(2.2), Cm(2.5), Cm(2.6), Cm(2.5)],
)

add_styled_para(doc, "Metrik Evaluasi", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Performa model diukur menggunakan akurasi, ", None, None),
        ("precision", None, True),
        (" makro, ", None, None),
        ("recall", None, True),
        (" makro, ", None, None),
        ("F1-score", None, True),
        (" makro, serta ", None, None),
        ("ROC-AUC", None, True),
        (" yang dihitung secara ", None, None),
        ("out-of-fold", None, True),
        (" (OOF) dari seluruh prediksi uji pada 5 ", None, None),
        ("fold", None, True),
        (".", None, None),
    ],
    style="Text",
)

# ─── III. HASIL DAN PEMBAHASAN (Heading 1 -> III.) ────────────────────────────
add_styled_para(doc, "Hasil dan Pembahasan", style="Heading 1")

add_styled_para(doc, "Hasil Evaluasi Keseluruhan", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Table 5 merangkum hasil evaluasi model ", None, None),
        ("Extra Trees Classifier", None, True),
        (" pada 184 citra. Model mencapai akurasi OOF sebesar 80.43% dan ROC-AUC sebesar 87.67%, "
         "yang menunjukkan kemampuan diskriminasi yang baik antara kelas berantakan dan rapi.", None, None),
    ],
    style="Text",
)

add_table_eltikom(
    doc,
    "Table 5. Ringkasan metrik evaluasi model (OOF 5-Fold Stratified CV).",
    ["Metrik Evaluasi", "Nilai"],
    [
        ["Akurasi OOF", "80.43%"],
        ["Akurasi rata-rata per fold", "80.45% ± 4.26%"],
        ["Precision makro", "80.50%"],
        ["Recall makro", "80.41%"],
        ["F1-score makro (OOF)", "80.41%"],
        ["F1-score makro per fold", "80.32% ± 4.42%"],
        ["ROC-AUC", "87.67%"],
    ],
    col_widths=[Cm(7.5), Cm(4.5)],
)

add_styled_para(doc, "Analisis per Fold dan Confusion Matrix", style="Heading 2")
add_styled_para(
    doc,
    "Detail performa pada masing-masing fold ditunjukkan pada Figure 1 dan Table 6. "
    "Akurasi tertinggi dicapai pada Fold 1 dan Fold 4 (83.78%), sedangkan akurasi terendah "
    "terjadi pada Fold 2 (72.97%).",
    style="Text",
)

add_figure(
    doc,
    os.path.join(FIG_DIR, "fold_accuracy.png"),
    "Figure 1. Akurasi per fold pada skema 5-Fold Stratified Cross-Validation.",
    width=Cm(11.5),
)

add_table_eltikom(
    doc,
    "Table 6. Detail hasil evaluasi per fold.",
    ["Fold", "Data Latih", "Data Uji", "Akurasi", "F1-score Makro", "Best Inner CV F1"],
    [
        ["1", "147", "37", "83.78%", "83.68%", "76.79%"],
        ["2", "147", "37", "72.97%", "72.47%", "80.26%"],
        ["3", "147", "37", "78.38%", "78.36%", "76.68%"],
        ["4", "147", "37", "83.78%", "83.77%", "78.33%"],
        ["5", "148", "36", "83.33%", "83.33%", "76.24%"],
        ["Rata-rata", "-", "-", "80.45%", "80.32%", "-"],
    ],
    col_widths=[Cm(2.0), Cm(2.3), Cm(2.3), Cm(2.5), Cm(2.8), Cm(3.0)],
)

add_mixed_para(
    doc,
    [
        ("Berdasarkan ", None, None),
        ("confusion matrix", None, True),
        (" OOF pada Figure 2 dan Table 7, dari 93 citra berantakan sebanyak 77 diprediksi benar "
         "(82.80%) dan 16 salah diprediksi sebagai rapi. Sementara itu, dari 91 citra rapi sebanyak "
         "71 diprediksi benar (78.02%) dan 20 salah diprediksi sebagai berantakan.", None, None),
    ],
    style="Text",
)

add_figure(
    doc,
    os.path.join(FIG_DIR, "confusion_matrix.png"),
    "Figure 2. Confusion matrix agregasi out-of-fold.",
    width=Cm(9.5),
)

add_table_eltikom(
    doc,
    "Table 7. Confusion matrix model (agregasi OOF).",
    ["Label Aktual \\ Prediksi", "Berantakan", "Rapi"],
    [
        ["Berantakan (93)", "77", "16"],
        ["Rapi (91)", "20", "71"],
    ],
    col_widths=[Cm(5.0), Cm(4.0), Cm(4.0)],
)

add_styled_para(doc, "Analisis Kepentingan Fitur dan Keterbatasan", style="Heading 2")
add_mixed_para(
    doc,
    [
        ("Figure 3 dan Table 8 memperlihatkan 10 fitur dengan skor kepentingan (", None, None),
        ("feature importance", None, True),
        (") tertinggi pada model final. Enam dari sepuluh fitur teratas berasal dari kelompok LBP, "
         "yang menunjukkan bahwa pola tekstur lokal merupakan pembeda utama antara rak sepatu rapi "
         "dan berantakan, diikuti oleh rerata ", None, None),
        ("hue", None, True),
        (" (mean_h) dan fitur tata letak spasial.", None, None),
    ],
    style="Text",
)

add_figure(
    doc,
    os.path.join(FIG_DIR, "feature_importance.png"),
    "Figure 3. Sepuluh fitur terpenting berdasarkan model Extra Trees Classifier.",
    width=Cm(12.0),
)

add_table_eltikom(
    doc,
    "Table 8. Sepuluh fitur dengan tingkat kepentingan tertinggi.",
    ["Peringkat", "Nama Fitur", "Kelompok", "Skor Kepentingan"],
    [
        ["1", "lbp_3", "LBP", "0.0462"],
        ["2", "mean_h", "HSV", "0.0461"],
        ["3", "lbp_7", "LBP", "0.0345"],
        ["4", "lbp_1", "LBP", "0.0344"],
        ["5", "lbp_9", "LBP", "0.0305"],
        ["6", "spatial_band_density_std", "Spasial", "0.0300"],
        ["7", "spatial_band_mid_density", "Spasial", "0.0300"],
        ["8", "skew_g", "RGB", "0.0291"],
        ["9", "lbp_4", "LBP", "0.0285"],
        ["10", "lbp_6", "LBP", "0.0281"],
    ],
    col_widths=[Cm(2.2), Cm(5.5), Cm(3.0), Cm(3.5)],
)

add_mixed_para(
    doc,
    [
        ("Keterbatasan penelitian ini meliputi jumlah sampel yang masih terbatas (184 citra), tidak "
         "diterapkannya augmentasi data, serta penggunaan fitur ", None, None),
        ("handcrafted", None, True),
        (" tanpa perbandingan langsung dengan arsitektur ", None, None),
        ("Convolutional Neural Network", None, True),
        (" (CNN).", None, None),
    ],
    style="Text",
)

# ─── IV. KESIMPULAN (Heading 1 -> IV.) ────────────────────────────────────────
add_styled_para(doc, "Kesimpulan", style="Heading 1")
add_mixed_para(
    doc,
    [
        ("Penelitian ini berhasil membangun sistem klasifikasi kerapian rak sepatu menggunakan 42 "
         "fitur citra digital dan algoritma ", None, None),
        ("Extra Trees Classifier", None, True),
        (" dengan akurasi OOF sebesar 80.43%, ", None, None),
        ("F1-score", None, True),
        (" makro 80.41%, dan ROC-AUC 87.67% pada 184 citra unik. Fitur tekstur LBP dan komponen "
         "warna ", None, None),
        ("hue", None, True),
        (" terbukti memberikan kontribusi terbesar. Penelitian selanjutnya disarankan untuk "
         "memperbesar ukuran dataset, menerapkan augmentasi citra, serta membandingkan performa "
         "dengan model ", None, None),
        ("deep learning", None, True),
        (" untuk meningkatkan generalisasi sistem.", None, None),
    ],
    style="Text",
)

# ─── Bagian akhir sesuai template ELTIKOM (style: Reference Head & Text) ──────
add_styled_para(doc, "Declaration of AI and AI assisted technologies in the writing process", style="Reference Head")
add_styled_para(
    doc,
    "During the preparation of this work the author(s) used [PERLU DIISI: NAME TOOL / SERVICE] in order to [PERLU DIISI: REASON]. "
    "After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the publication.",
    style="Text",
)

add_styled_para(doc, "CRediT Authorship Contribution Statement", style="Reference Head")
add_styled_para(
    doc,
    "[PERLU DIISI: Nama Penulis Pertama]: Conceptualization, Data curation, Formal Analysis, Investigation, Software, Validation, Visualization, Writing – original draft.\n"
    "[PERLU DIISI: Nama Penulis Kedua]: Conceptualization, Supervision, Validation, Writing – review & editing.\n"
    "[PERLU DIISI: Nama Penulis Ketiga]: Formal Analysis, Investigation, Resources, Software.",
    style="Text",
)

add_styled_para(doc, "Declaration of Competing Interest", style="Reference Head")
add_styled_para(
    doc,
    "The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.",
    style="Text",
)

add_styled_para(doc, "Acknowledgment", style="Reference Head")
add_styled_para(
    doc,
    "Penulis mengucapkan terima kasih kepada seluruh pihak yang telah berkontribusi dalam pengumpulan dataset di lingkungan kampus. [PERLU DIISI: Ucapan terima kasih khusus jika ada]",
    style="Text",
)

add_styled_para(doc, "Data Availability", style="Reference Head")
add_styled_para(doc, "Data will be made available on request.", style="Text")

add_styled_para(doc, "Funding", style="Reference Head")
add_styled_para(doc, "[PERLU DIISI: Keterangan pendanaan atau 'This research received no external funding.']", style="Text")

# ─── References (style: Reference Head + references auto-numbered) ───────────
add_styled_para(doc, "References", style="Reference Head")

refs = [
    'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.',
    'P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," Machine Learning, vol. 63, no. 1, pp. 3–42, 2006.',
    'T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," IEEE Trans. Pattern Anal. Mach. Intell., vol. 24, no. 7, pp. 971–987, Jul. 2002.',
    'R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural features for image classification," IEEE Trans. Syst. Man Cybern., vol. SMC-3, no. 6, pp. 610–621, Nov. 1973.',
    'J. Canny, "A computational approach to edge detection," IEEE Trans. Pattern Anal. Mach. Intell., vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.',
    'D. H. Ballard, "Generalizing the Hough transform to detect arbitrary shapes," Pattern Recognition, vol. 13, no. 2, pp. 111–122, 1981.',
    'L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.',
    'Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, no. 7553, pp. 436–444, May 2015, doi: 10.1038/nature14539.',
    'L. Alzubaidi, J. Zhang, A. J. Humaidi, A. Al-Dujaili, Y. Duan, O. Al-Shamma, J. Santamaría, M. A. Fadhel, M. Al-Amidie, and L. Farhan, "Review of deep learning: concepts, CNN architectures, challenges, applications, future directions," J. Big Data, vol. 8, no. 1, art. 53, 2021, doi: 10.1186/s40537-021-00444-8.',
    'O. Russakovsky, J. Deng, H. Su, J. Krause, S. Satheesh, S. Ma, Z. Huang, A. Karpathy, A. Khosla, M. Bernstein, A. C. Berg, and L. Fei-Fei, "ImageNet large scale visual recognition challenge," Int. J. Comput. Vis., vol. 115, no. 3, pp. 211–252, 2015, doi: 10.1007/s11263-015-0816-y.',
    'L. Alzubaidi, M. A. Fadhel, O. Al-Shamma, J. Zhang, J. Santamaría, Y. Duan, and S. R. Oleiwi, "Towards a better understanding of transfer learning for medical imaging: A case study," Appl. Sci., vol. 10, no. 13, art. 4523, 2020, doi: 10.3390/app10134523.',
    '[CARI REFERENSI: tambahkan referensi hingga minimal 25 referensi sesuai ketentuan Jurnal ELTIKOM, dengan 80% dari 10 tahun terakhir]',
]

for ref in refs:
    add_styled_para(doc, ref, style="references")

doc.save(OUT_FILE)
print(f"Saved using official template: {OUT_FILE}")
