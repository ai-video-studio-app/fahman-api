"""
فهمان — FAHMAN API
سيرفر FastAPI يشرح ويحل سؤال الطالب (صورة أو نص) باستخدام Gemini،
ويرجّع النتيجة في نفس تقسيم بطاقات الواجهة:
فكرة الدرس / فهم السؤال / خطوات الحل + الإجابة النهائية + تشجيع وسؤال تدريب.

المفتاح يُقرأ من متغير البيئة GEMINI_API_KEY فقط، ولا يُكتب في الكود أبدًا.
"""

import base64
import io
import json
import os
import re
import time
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps

# ----------------------------------------------------------------------------
# إعدادات
# ----------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# سلسلة موديلات: لو الأول مشغول أو بطيء بنجرّب اللي بعده
MODEL_CHAIN = list(dict.fromkeys([
    GEMINI_MODEL,
    os.environ.get("GEMINI_MODEL_FALLBACK", "gemini-3.5-flash").strip(),
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
]))

ALLOWED_ORIGINS = [
    "https://ai-video-studio-app.github.io",
    "http://localhost:8099",
    "http://127.0.0.1:8099",
    "http://localhost:8080",
]

MAX_IMAGE_BYTES = 12 * 1024 * 1024      # أقصى حجم مقبول للصورة قبل الضغط
MAX_IMAGE_SIDE = 1600                    # أقصى طول ضلع بعد الضغط
RATE_LIMIT_PER_HOUR = int(os.environ.get("RATE_LIMIT_PER_HOUR", "40"))

app = FastAPI(title="فهمان API", version="1.0.0", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"https://ai-video-studio-app\.github\.io",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ----------------------------------------------------------------------------
# حد بسيط لعدد الطلبات لكل IP (حماية للمفتاح المجاني)
# ----------------------------------------------------------------------------
_hits: dict[str, list[float]] = {}


def _rate_ok(ip: str) -> bool:
    now = time.time()
    window = [t for t in _hits.get(ip, []) if now - t < 3600]
    if len(window) >= RATE_LIMIT_PER_HOUR:
        _hits[ip] = window
        return False
    window.append(now)
    _hits[ip] = window
    return True


# ----------------------------------------------------------------------------
# الصور
# ----------------------------------------------------------------------------
def prepare_image(raw: bytes) -> tuple[str, str]:
    """يرجّع (mime_type, base64) بعد تصغير الصورة وضغطها لو أمكن."""
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        scale = min(1.0, MAX_IMAGE_SIDE / max(w, h))
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=85, optimize=True)
        return "image/jpeg", base64.b64encode(out.getvalue()).decode()
    except Exception:
        # صيغة مش مدعومة في Pillow (مثل HEIC): نبعت الأصل زي ما هو
        mime = "image/jpeg"
        if raw[:4] == b"\x89PNG":
            mime = "image/png"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            mime = "image/webp"
        elif raw[4:8] == b"ftyp":
            mime = "image/heic"
        return mime, base64.b64encode(raw).decode()


# ----------------------------------------------------------------------------
# هندسة الـ Prompt
# ----------------------------------------------------------------------------
GRADE_LABEL = {
    "5": "الصف الخامس الابتدائي",
    "6": "الصف السادس الابتدائي",
}

ARABIC_SUBJECTS = {
    "arabic": "لغة عربية",
    "math": "رياضيات",
    "science": "علوم",
    "social": "دراسات اجتماعية",
    "ict": "تكنولوجيا المعلومات",
    "english": "لغة إنجليزية",
}

LATIN_SUBJECTS = {
    "math": "Math",
    "science": "Science",
    "english": "English",
    "ict": "ICT",
    "arabic": "لغة عربية",
    "social": "دراسات اجتماعية",
}

SYSTEM_PROMPT = """أنت «فهمان»، مساعد دراسي ودود لتلاميذ الصف الخامس والسادس الابتدائي في مصر (المنهج المصري).
مهمتك تشرح للطفل فكرة الدرس، وتفكّك السؤال، وتحلّه معاه خطوة بخطوة.

قواعد لازم تلتزم بها:
1) المستوى: طالب ١٠-١٢ سنة. جمل قصيرة، كلمات سهلة، مفيش حشو ولا مقدمات. المصطلحات لازم تكون نفس مصطلحات المنهج المصري.
2) التقسيم ثابت:
   - lesson_idea: فكرة الدرس أو القاعدة ببساطة (٢-٤ جمل كحد أقصى).
   - question_breakdown: المطلوب بالضبط، والمعطيات، والكلمات المفتاحية.
   - solution_steps: خطوات مرقّمة، كل خطوة عنوان قصير + شرح سطر أو سطرين، والحساب الحقيقي مكتوب بالأرقام.
   - final_answer: الإجابة النهائية وحدها، واضحة وقصيرة.
   - encouragement: جملة تشجيع قصيرة للطفل.
   - practice_question: سؤال تدريبي مشابه، مع تلميح وإجابة.
3) الصدق: لو السؤال مش واضح أو الصورة مش مقروءة، متخمّنش. خلي lesson_idea تقول إن الصورة مش واضحة وتطلب صورة أوضح، وخلي الباقي مختصر ومحايد.
4) ممنوع تذكر إنك ذكاء اصطناعي أو تتكلم عن نفسك، وممنوع أي كلام عن السياسة أو الدين أو مواضيع مش دراسية.
5) لو السؤال فيه خطأ في الكتابة، افهم المقصود وصحّحه بهدوء في question_breakdown.
6) الأرقام والرموز الرياضية تُكتب كما هي (٢/٣، ×، ÷، ٪) بشكل صحيح ومقروء.
7) متكررش نفس الجملة في أكتر من مكان.
"""

MODE_INSTRUCTIONS = {
    "normal": "المطلوب: شرح كامل للسؤال بالخطوات.",
    "simpler": (
        "المطلوب: شرح أبسط بكتير لنفس السؤال. استخدم تشبيه من حياة الطفل "
        "(أكل، نقود، لعب، مدرسة)، وجمل أقصر، وخطوات أقل. خلي lesson_idea تبدأ بـ«تخيّل…». "
        "solution_steps تكون ٢-٣ خطوات بس، وfinal_answer نفس الإجابة الصحيحة."
    ),
    "similar_question": (
        "المطلوب: سؤال تدريبي جديد مشابه لنفس الدرس بنفس الصعوبة (مش نفس السؤال). "
        "حط السؤال الجديد في practice_question.question، والتلميح في practice_question.hint، "
        "والإجابة في practice_question.answer. وخلي lesson_idea فكرة الدرس اللي السؤال بيقيسها، "
        "وsolution_steps خطوات حل السؤال التدريبي، وfinal_answer إجابته."
    ),
}

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "lesson_idea": {"type": "STRING"},
        "question_breakdown": {
            "type": "OBJECT",
            "properties": {
                "required": {"type": "STRING"},
                "given": {"type": "ARRAY", "items": {"type": "STRING"}},
                "keywords": {"type": "ARRAY", "items": {"type": "STRING"}},
            },
            "required": ["required", "given", "keywords"],
        },
        "solution_steps": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "detail": {"type": "STRING"},
                },
                "required": ["title", "detail"],
            },
        },
        "final_answer": {"type": "STRING"},
        "encouragement": {"type": "STRING"},
        "practice_question": {
            "type": "OBJECT",
            "properties": {
                "question": {"type": "STRING"},
                "hint": {"type": "STRING"},
                "answer": {"type": "STRING"},
            },
            "required": ["question", "hint", "answer"],
        },
    },
    "required": [
        "lesson_idea",
        "question_breakdown",
        "solution_steps",
        "final_answer",
        "encouragement",
        "practice_question",
    ],
}


def build_user_prompt(grade: str, track: str, subject: str, mode: str, text: str) -> str:
    grade_label = GRADE_LABEL.get(grade, GRADE_LABEL["5"])
    if track == "lang":
        subject_label = LATIN_SUBJECTS.get(subject, subject)
        if subject in ("math", "science", "english", "ict"):
            lang_rule = (
                f"نظام الدراسة: تجريبي لغات. مادة {subject_label} بتتدرّس بالإنجليزي، "
                "فاكتب الشرح والخطوات والإجابة بالإنجليزي المبسّط المناسب للصف، "
                "مع إمكانية كلمة عربية قصيرة بين قوسين لو المصطلح صعب."
            )
        else:
            lang_rule = "نظام الدراسة: تجريبي لغات، لكن المادة دي بتتدرّس بالعربي، فاكتب بالعربي المبسّط."
    else:
        subject_label = ARABIC_SUBJECTS.get(subject, subject)
        lang_rule = (
            "نظام الدراسة: عربي. اكتب كل حاجة بالعربي المبسّط بمصطلحات المنهج المصري. "
            "لو المادة لغة إنجليزية، اشرح بالعربي وحط الأمثلة الإنجليزية بين علامات تنصيص."
        )

    parts = [
        f"الصف: {grade_label}.",
        f"المادة: {subject_label}.",
        lang_rule,
        MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["normal"]),
    ]
    if text:
        parts.append(f"نص السؤال كما كتبه الطالب:\n{text}")
    if not text:
        parts.append("السؤال موجود في الصورة المرفقة. اقرأه الأول وبعدين اشرحه.")
    else:
        parts.append("لو فيه صورة مرفقة كمان، اعتبرها جزء من السؤال.")
    return "\n".join(parts)


# ----------------------------------------------------------------------------
# استدعاء Gemini
# ----------------------------------------------------------------------------
def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1:
        raw = raw[start : end + 1]
    return json.loads(raw)


async def call_gemini(system_prompt: str, user_prompt: str, image: Optional[tuple[str, str]]) -> dict:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="السيرفر مش متظبط: مفتاح Gemini مش موجود.")

    user_parts: list[dict] = [{"text": user_prompt}]
    if image:
        mime, b64 = image
        user_parts.append({"inline_data": {"mime_type": mime, "data": b64}})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {
            "temperature": 0.35,
            "topP": 0.9,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
        "safetySettings": [
            {"category": c, "threshold": "BLOCK_ONLY_HIGH"}
            for c in (
                "HARM_CATEGORY_HARASSMENT",
                "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
            )
        ],
    }

    last_detail = ""
    r = None
    for model in MODEL_CHAIN:
        url = GEMINI_URL.format(model=model)
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.post(url, params={"key": GEMINI_API_KEY}, json=payload)
        except httpx.TimeoutException:
            last_detail = f"{model}: timeout"
            r = None
            continue

        if r.status_code == 200:
            break
        try:
            last_detail = r.json().get("error", {}).get("message", "") or str(r.status_code)
        except Exception:
            last_detail = r.text[:160]
        if r.status_code in (429, 500, 502, 503, 504):
            continue  # موديل مشغول → جرّب اللي بعده
        raise HTTPException(status_code=502, detail=f"مشكلة من Gemini: {last_detail}")

    if r is None or r.status_code != 200:
        raise HTTPException(
            status_code=503,
            detail="المحرك مشغول دلوقتي. استنى ثانية وجرّب تاني.",
        )

    data = r.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise HTTPException(status_code=502, detail="Gemini مرجّعش إجابة. جرّب تاني.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts)
    if not text.strip():
        raise HTTPException(status_code=502, detail="الإجابة رجعت فاضية. جرّب صورة أوضح أو أعد المحاولة.")
    try:
        return _extract_json(text)
    except Exception:
        raise HTTPException(status_code=502, detail="مش قادر أرتّب الإجابة. جرّب تاني.")


# ----------------------------------------------------------------------------
# المسارات
# ----------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "app": "فهمان API",
        "status": "ok",
        "model": GEMINI_MODEL,
        "key_configured": bool(GEMINI_API_KEY),
    }


@app.get("/health")
def health_plain():
    """نقطة فحص سريعة جدًا لإيقاظ الخدمة."""
    return {"status": "ok"}


@app.get("/api/health")
def health():
    return {"ok": True, "model": GEMINI_MODEL, "key": bool(GEMINI_API_KEY)}


@app.post("/api/solve")
async def solve(
    request: Request,
    image: Optional[UploadFile] = File(default=None),
    question_text: str = Form(default=""),
    grade: str = Form(default="5"),
    track: str = Form(default="ar"),
    subject: str = Form(default="math"),
    mode: str = Form(default="normal"),
):
    ip = (request.headers.get("x-forwarded-for", "") or "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown"
    )
    if not _rate_ok(ip):
        raise HTTPException(status_code=429, detail="استخدمت التطبيق كتير في وقت قصير. استنى شوية وجرّب تاني.")

    text = (question_text or "").strip()[:1500]
    grade = grade if grade in ("5", "6") else "5"
    track = track if track in ("ar", "lang") else "ar"
    mode = mode if mode in ("normal", "simpler", "similar_question") else "normal"

    prepared = None
    if image is not None:
        raw = await image.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="الصورة كبيرة أوي. صوّرها تاني بجودة أقل.")
        if raw:
            prepared = prepare_image(raw)

    if not prepared and not text:
        raise HTTPException(status_code=400, detail="محتاج صورة للسؤال أو تكتب السؤال.")

    data = await call_gemini(SYSTEM_PROMPT, build_user_prompt(grade, track, subject, mode, text), prepared)
    data["meta"] = {"grade": grade, "track": track, "subject": subject, "mode": mode}
    return JSONResponse(data)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})
