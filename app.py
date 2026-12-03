import os
import re
import html
import uuid
import joblib

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for
)

# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "email_classifier_3kelas.joblib")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

loaded = joblib.load(MODEL_PATH)
model = loaded["model"]
LABEL_NAMES = loaded["label_names"]

history = []


# ==================================================
# 2. MEMBERSIHKAN TEKS EMAIL
# ==================================================
def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", " EMAILTOKEN ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==================================================
# 3. INDIKATOR KLASIFIKASI (SUBJECT & ISI EMAIL)
# ==================================================
INDICATORS = {
    "Phishing": [
        {
            "keywords": [
                "urgent", "immediately", "action required", "24 hours",
                "segera", "secepatnya", "batas waktu"
            ],
            "weight": 0.25,
            "explanation": "Mengandung kalimat yang mendesak penerima untuk segera bertindak."
        },
        {
            "keywords": [
                "verify", "verifikasi", "confirm", "konfirmasi",
                "verify your account", "confirm your identity", "konfirmasi identitas"
            ],
            "weight": 0.35,
            "explanation": "Meminta penerima melakukan verifikasi atau konfirmasi identitas/akun."
        },
        {
            "keywords": [
                "bank account", "personal information", "credit card",
                "social security", "account details", "nomor rekening",
                "informasi pribadi", "kode otp", "pin"
            ],
            "weight": 0.45,
            "explanation": "Meminta data sensitif seperti rekening bank, informasi pribadi, atau kredensial."
        },
        {
            "keywords": [
                "suspended", "blocked", "disabled", "restricted", "unauthorized",
                "ditangguhkan", "diblokir", "dinonaktifkan", "tidak sah"
            ],
            "weight": 0.35,
            "explanation": "Mengandung pemberitahuan ancaman penangguhan, pemblokiran, atau akses ilegal."
        },
        {
            "keywords": ["password", "kata sandi", "login credentials", "reset password"],
            "weight": 0.40,
            "explanation": "Meminta atau menyebut kata sandi maupun kredensial login akun."
        },
        {
            "keywords": [
                "click here", "click the link", "provided link", "following link",
                "klik link", "klik tautan", "tautan berikut", "link di bawah",
                "http://", "https://", "www."
            ],
            "weight": 0.30,
            "explanation": "Mengarahkan penerima untuk mengeklik tautan eksternal tertentu."
        },
        {
            "keywords": [
                "tax refund", "security alert", "unusual activity",
                "pengembalian pajak", "pencairan dana", "keamanan akun", "aktivitas mencurigakan"
            ],
            "weight": 0.35,
            "explanation": "Menggunakan dalih peringatan keamanan akun atau pencairan dana."
        }
    ],

    "Spam": [
        {
            "keywords": ["discount", "promo", "sale", "deal", "diskon", "penawaran", "cashback"],
            "weight": 0.30,
            "explanation": "Mengandung kata-kata promosi, diskon, atau penawaran komersial."
        },
        {
            "keywords": ["free", "gratis", "winner", "congratulations", "lottery", "menang", "pemenang", "undian"],
            "weight": 0.30,
            "explanation": "Mengandung klaim hadiah, kemenangan undian, atau penawaran gratis."
        },
        {
            "keywords": ["buy now", "order now", "subscribe", "beli sekarang", "pesan sekarang", "daftar gratis"],
            "weight": 0.30,
            "explanation": "Mengandung ajakan komersial untuk segera membeli atau mendaftar."
        },
        {
            "keywords": ["limited offer", "special offer", "penawaran terbatas", "promo spesial"],
            "weight": 0.25,
            "explanation": "Menggunakan penawaran terbatas untuk menarik perhatian penerima."
        }
    ],

    "Normal": [
        {
            "keywords": ["meeting", "rapat", "schedule", "jadwal", "agenda", "conference", "seminar"],
            "weight": 0.25,
            "explanation": "Membahas kegiatan rapat, jadwal kerja, atau agenda akademik."
        },
        {
            "keywords": ["attached", "attachment", "terlampir", "lampiran", "document", "dokumen", "file"],
            "weight": 0.25,
            "explanation": "Mengandung konteks pengiriman dokumen atau lampiran kerja."
        },
        {
            "keywords": ["thank you", "terima kasih", "regards", "sincerely", "salam"],
            "weight": 0.20,
            "explanation": "Mengandung ungkapan korespondensi profesional biasa."
        },
        {
            "keywords": ["report", "laporan", "project", "proyek", "update", "review", "tugas"],
            "weight": 0.25,
            "explanation": "Membahas laporan, pembaruan pekerjaan, atau kegiatan proyek."
        }
    ]
}


# ==================================================
# 4. PREDIKSI HYBRID (MODEL ML + ANALISIS SUBJECT & BODY)
# ==================================================
def predict_email(subject, body):
    # 1. Probabilitas dasar dari model Multinomial Naive Bayes (.joblib)
    # Memberi bobot lebih pada isi (body) dengan menggabungkan subject + body bersih
    cleaned_full = clean_text(subject + " " + body)
    raw_probs = model.predict_proba([cleaned_full])[0]

    scores = {
        LABEL_NAMES[int(class_id)]: float(prob)
        for class_id, prob in zip(model.classes_, raw_probs)
    }

    # Jika hanya isi (body) yang diisi atau teks panjang, evaluasi juga body secara mandiri
    if body.strip():
        cleaned_body = clean_text(body)
        body_probs = model.predict_proba([cleaned_body])[0]
        for class_id, prob in zip(model.classes_, body_probs):
            label = LABEL_NAMES[int(class_id)]
            # Gabungkan 40% skor gabungan + 60% skor khusus isi email (body)
            scores[label] = (0.4 * scores[label]) + (0.6 * float(prob))

    # 2. Penyesuaian skor berdasarkan bukti indikator di dalam Subject & Body
    subject_lower = subject.lower()
    body_lower = body.lower()

    for category, rules in INDICATORS.items():
        for rule in rules:
            in_subj = any(kw in subject_lower for kw in rule["keywords"])
            in_body = any(kw in body_lower for kw in rule["keywords"])

            # Bukti di isi email (body) mendapat bobot 1.5x lebih kuat daripada subject
            if in_body:
                scores[category] += rule["weight"] * 1.5
            if in_subj:
                scores[category] += rule["weight"]

    # Normalisasi ulang total skor menjadi persentase (0% - 100%)
    total_score = sum(scores.values())
    probabilities = {
        cat: round((val / total_score) * 100, 2)
        for cat, val in scores.items()
    }

    # Pastikan total persentase genap 100.00%
    best_category = max(probabilities, key=probabilities.get)
    diff = round(100.0 - sum(probabilities.values()), 2)
    probabilities[best_category] = round(probabilities[best_category] + diff, 2)

    return best_category, probabilities


# ==================================================
# 5. MENGANALISIS ALASAN KLASIFIKASI (SUBJECT & BODY)
# ==================================================
def explain_classification(category, subject, body):
    subject_lower = subject.lower()
    body_lower = body.lower()
    reasons = []

    for indicator in INDICATORS.get(category, []):
        in_subject = [kw for kw in indicator["keywords"] if kw in subject_lower]
        in_body = [kw for kw in indicator["keywords"] if kw in body_lower]

        if in_subject or in_body:
            lokasi_list = []
            if in_subject:
                lokasi_list.append(f"Subject: {', '.join(in_subject)}")
            if in_body:
                lokasi_list.append(f"Isi Email: {', '.join(in_body)}")

            reasons.append({
                "keyword": " | ".join(lokasi_list),
                "explanation": indicator["explanation"]
            })

    if not reasons:
        if category == "Normal":
            reasons.append({
                "keyword": "Subject & Isi Email Bersih",
                "explanation": "Tidak ditemukan indikator phishing maupun spam pada subject maupun isi email."
            })
        elif category == "Phishing":
            reasons.append({
                "keyword": "Pola Teks Subject & Isi Email",
                "explanation": "Struktur kalimat pada subject dan isi email memiliki kemiripan tinggi dengan pola phishing."
            })
        else:
            reasons.append({
                "keyword": "Pola Teks Subject & Isi Email",
                "explanation": "Struktur kalimat pada subject dan isi email memiliki kemiripan tinggi dengan pola spam."
            })

    return reasons


# ==================================================
# 6. HALAMAN UTAMA DASHBOARD
# ==================================================
@app.route("/", methods=["GET", "POST"])
def dashboard():
    result = None
    probabilities = None
    reasons = []

    subject = ""
    body = ""
    error = None

    if request.method == "POST":
        subject = request.form.get("subject", "").strip()
        body = request.form.get("body", "").strip()

        if not subject and not body:
            error = "Masukkan subject atau isi email terlebih dahulu."
        else:
            result, probabilities = predict_email(subject, body)
            reasons = explain_classification(result, subject, body)

            history.insert(0, {
                "id": uuid.uuid4().hex,
                "subject": subject or "(Tanpa subject)",
                "result": result,
                "probabilities": probabilities,
                "reasons": reasons
            })

    total = len(history)
    normal_count = sum(1 for item in history if item["result"] == "Normal")
    phishing_count = sum(1 for item in history if item["result"] == "Phishing")
    spam_count = sum(1 for item in history if item["result"] == "Spam")

    return render_template(
        "dashboard.html",
        result=result,
        probabilities=probabilities,
        reasons=reasons,
        subject=subject,
        body=body,
        error=error,
        history=history,
        total=total,
        normal_count=normal_count,
        phishing_count=phishing_count,
        spam_count=spam_count
    )


# ==================================================
# 7. MENGHAPUS RIWAYAT
# ==================================================
@app.route("/delete_history/<history_id>", methods=["POST"])
def delete_history(history_id):
    global history
    history = [item for item in history if item["id"] != history_id]
    return redirect(url_for("dashboard"))


@app.route("/clear_history", methods=["POST"])
def clear_history():
    history.clear()
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    app.run(debug=True)