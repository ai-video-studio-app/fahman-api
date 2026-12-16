# فهمان — API (FastAPI + Gemini)

## المسار
`POST /api/solve` (multipart/form-data)

| الحقل | النوع | إلزامي | الوصف |
|---|---|---|---|
| `image` | ملف صورة | لا | صورة السؤال (JPG/PNG/WEBP/HEIC) |
| `question_text` | نص | لا | السؤال مكتوب |
| `grade` | `5` أو `6` | لا | الصف (افتراضي 5) |
| `track` | `ar` أو `lang` | لا | النظام (افتراضي ar) |
| `subject` | `math`/`science`/`arabic`/`social`/`ict`/`english` | لا | المادة |
| `mode` | `normal`/`simpler`/`similar_question` | لا | نوع الطلب |

لازم صورة أو نص، ولو الاتنين موجودين بيتعالجوا مع بعض.

## الرد
```json
{
  "lesson_idea": "…",
  "question_breakdown": { "required": "…", "given": ["…"], "keywords": ["…"] },
  "solution_steps": [{ "title": "…", "detail": "…" }],
  "final_answer": "…",
  "encouragement": "…",
  "practice_question": { "question": "…", "hint": "…", "answer": "…" },
  "meta": { "grade": "5", "track": "ar", "subject": "math", "mode": "normal", "model": "…" }
}
```

## التشغيل محليًا
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...
uvicorn main:app --reload --port 8000
```

## الأمان
- المفتاح من متغير البيئة `GEMINI_API_KEY` فقط.
- CORS مفتوح لرابط الواجهة على GitHub Pages.
- حد 40 طلب في الساعة لكل IP.
- الصور بتتصغّر لـ 1600px وبتتحول JPEG قبل ما تتبعت لـ Gemini.
