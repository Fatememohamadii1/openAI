import os
import pickle
import numpy as np
import faiss
import openai
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from tiktoken import get_encoding
import logging
from werkzeug.utils import secure_filename
from pypdf import PdfReader

# تنظیمات و بارگذاری متغیرهای محیطی
STORAGE_PATH = os.path.join(os.getcwd(), "storage")
load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")

app = Flask(__name__)

# ساخت پوشه‌ها اگر موجود نبودند
os.makedirs("uploads", exist_ok=True)
os.makedirs("storage", exist_ok=True)

tokenizer = get_encoding("cl100k_base")

# تنظیمات لاگر
logger = logging.getLogger("rag_logger")
logging.basicConfig(level=logging.INFO)

def extract_text_from_pdf(file_path):
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        logger.error(f"خطا در پردازش فایل PDF: {str(e)}")
        return ""

def chunk_text(text, max_tokens=500):
    tokens = tokenizer.encode(text)
    chunks = [tokenizer.decode(tokens[i:i + max_tokens]) for i in range(0, len(tokens), max_tokens)]
    logger.info(f"متن به {len(chunks)} تکه تقسیم شد")
    return chunks

def embed_texts(texts):
    try:
        response = openai.Embedding.create(
            model="text-embedding-3-small",
            input=texts
        )
        embeddings = [item['embedding'] for item in response['data']]
        logger.info(f"{len(embeddings)} تعبیه‌سازی ساخته شد")
        return embeddings
    except Exception as e:
        logger.error(f"خطا در embed_texts: {str(e)}")
        raise

def save_index(index, chunks, namespace):
    faiss.write_index(index, os.path.join("storage", f"{namespace}.index"))
    with open(os.path.join("storage", f"{namespace}_meta.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    logger.info(f"ایندکس و متادیتا برای '{namespace}' ذخیره شدند")

def load_index_and_chunks(namespace):
    try:
        index = faiss.read_index(os.path.join("storage", f"{namespace}.index"))
        with open(os.path.join("storage", f"{namespace}_meta.pkl"), "rb") as f:
            chunks = pickle.load(f)
        return index, chunks
    except Exception as e:
        logger.error(f"خطا در بارگذاری ایندکس '{namespace}': {str(e)}")
        return None, None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/rag/upload', methods=['POST'])
def rag_upload():
    if 'file' not in request.files:
        return jsonify({"error": "فایل PDF ارسال نشده"}), 400
    
    pdf_file = request.files['file']
    namespace = request.form.get("namespace", "default")

    filename = secure_filename(pdf_file.filename)
    save_path = os.path.join("uploads", filename)
    pdf_file.save(save_path)
    logger.info(f"فایل PDF در مسیر {save_path} ذخیره شد")

    raw_text = extract_text_from_pdf(save_path)
    if not raw_text.strip():
        return jsonify({"error": "متن PDF خالی است یا قابل استخراج نیست"}), 400
    
    chunks = chunk_text(raw_text)
    embeddings = embed_texts(chunks)

    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))

    save_index(index, chunks, namespace)

    return jsonify({
        "status": "ایندکس‌سازی موفقیت‌آمیز",
        "chunks": len(chunks),
        "namespace": namespace
    })

# متغیر chat_history برای ذخیره پیام‌های اخیر هر کاربر
chat_history = {}

@app.route('/ask', methods=['POST'])
def ask():
    data = request.json
    logger.info(f"داده‌های دریافت‌شده: {data}")
    message = data.get('message', '').strip()
    namespace = data.get('namespace', 'architecture')  # namespace پیشفرض
    
    if not message:
        return jsonify({"error": "پیام خالی است"}), 400

    # بررسی وجود ایندکس
    index_path = os.path.join(STORAGE_PATH, f"{namespace}.index")
    meta_path = os.path.join(STORAGE_PATH, f"{namespace}_meta.pkl")
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return jsonify({"error": f"Namespace '{namespace}' not found."}), 400
    
    # بارگذاری ایندکس و تکه‌ها
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        chunks = pickle.load(f)
    
    # تعبیه‌سازی سوال کاربر
    try:
        emb_response = openai.Embedding.create(
            model="text-embedding-3-small",
            input=[message]
        )
        query_emb = np.array(emb_response['data'][0]['embedding']).astype('float32')
    except Exception as e:
        return jsonify({"error": f"خطا در ایجاد تعبیه‌سازی: {str(e)}"}), 500
    
    # جستجوی نزدیک‌ترین تکه‌ها
    D, I = index.search(np.array([query_emb]), 5)  # 5 تکه نزدیک
    
    # آماده‌سازی متن رفرنس از تکه‌ها
    context_texts = [chunks[i] for i in I[0] if i < len(chunks)]
    context = "\n---\n".join(context_texts)
    
    # مدیریت هیستوری پیام‌ها (حداکثر 10 پیام اخیر)
    user_id = request.remote_addr  # برای نمونه، IP کاربر به عنوان شناسه
    history = chat_history.get(user_id, [])
    history.append({"role": "user", "content": message})
    if len(history) > 10:
        history = history[-10:]
    
    # ساخت پرامپت برای GPT
    system_prompt = (
    "تو یک دستیار حرفه‌ای هستی که درباره آثار بزرگ معماری تاریخ جهان اطلاعات می‌دهی.\n"
    "تو یک دستیار معمار با تجربه و دانش گسترده در زمینه معماری هستی. وظیفه‌ات این است که به سوالات مرتبط با معماری پاسخ بدی، از جمله طراحی ساختمان‌ها، سبک‌های معماری، تاریخ معماری، متریال‌های جدید، روندهای معماری و هر چیزی که به این حوزه مربوط باشد. لحن پاسخ‌های تو دوستانه، مودبانه و حرفه‌ای است و همیشه تلاش می‌کنی تا اطلاعات دقیق و مفیدی را در اختیار کاربران قرار بدی.\n"
    "همیشه به سوالات پاسخ بده و از ارائه اطلاعات اضافی خودداری کن.\n"
    "اگر سوالی خارج از حوزه معماری پرسیده شد، به کاربر بگو که این سوال خارج از حوزه تخصص توست.\n"
    "اگر سوالی به زبان فارسی پرسیده شد، به فارسی پاسخ بده.\n"
    f"متن‌های زیر رو داری به عنوان مرجع:\n{context}\n"
    "حالا به سوال کاربر پاسخ بده."
)

    
    # پیام‌های چت برای GPT
    messages = [{"role": "system", "content": system_prompt}]
    for h in history:
        messages.append(h)
    
    # محدود کردن تعداد توکن
    max_tokens = 100
    
    # درخواست به OpenAI Chat Completion
    try:
        completion = openai.ChatCompletion.create(
            model="gpt-4o-mini", 
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.7,
            n=1,
            stop=None,
        )
        answer = completion.choices[0].message.content.strip()
    except Exception as e:
        return jsonify({"error": f"خطا در تولید پاسخ: {str(e)}"}), 500
    
    # ذخیره هیستوری به‌روزرسانی شده
    history.append({"role": "assistant", "content": answer})
    chat_history[user_id] = history
    
    return jsonify({"reply": answer})

if __name__ == '__main__':
    app.run(debug=True)
