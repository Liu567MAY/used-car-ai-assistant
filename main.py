import logging
import os
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from routers import cars_routers, smart_chat_routers, rag_routers


# ============ 日志统一配置 ============
# 控制台 + 文件(滚动),所有模块 logging.getLogger(__name__) 自动生效
_LOG_DIR = "logs"
os.makedirs(_LOG_DIR, exist_ok=True)
_logging_fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")

_console = logging.StreamHandler()
_console.setFormatter(_logging_fmt)

_file = RotatingFileHandler(
    os.path.join(_LOG_DIR, "app.log"),
    maxBytes=10 * 1024 * 1024,   # 10MB 滚动
    backupCount=5,
    encoding="utf-8",
)
_file.setFormatter(_logging_fmt)

logging.basicConfig(level=logging.INFO, handlers=[_console, _file])
# ================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(cars_routers.router)
app.include_router(smart_chat_routers.router)
app.include_router(rag_routers.router)