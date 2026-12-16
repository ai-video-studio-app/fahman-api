"""نقطة تشغيل بديلة (Render / Uvicorn): نفس تطبيق FastAPI الموجود في api/index.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.index import app  # noqa: E402,F401
