from time import perf_counter
from typing import Any, Dict, List

import traceback
import logging
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .ocr_engine import ocr_engine

# --------------------------------------------------
# Debugフラグ
# True にすると traceback をレスポンスにも載せる
# False なら内部ログのみにしてクライアントには汎用エラーだけ返す
# --------------------------------------------------
DEBUG: bool = False

logger = logging.getLogger(__name__)
uvicorn_logger = logging.getLogger("uvicorn.error")

app = FastAPI()

APP_VERSION = os.getenv("APP_VERSION", "dev")
GIT_REV = os.getenv("GIT_REV", "unknown")
APP_ENV = os.getenv("APP_ENV", "local")

# ==============================
# 起動時ウォームアップ
# ==============================
@app.on_event("startup")
async def log_versions() -> None:
    uvicorn_logger.info(
        "App startup: version=%s git_rev=%s env=%s",
        APP_VERSION,
        GIT_REV,
        APP_ENV,
    )

@app.on_event("startup")
async def warmup_ocr() -> None:
    """
    コンテナ起動時に一度だけ OCR パイプラインを通して
    モデルをウォームアップする。
    """
    from io import BytesIO
    from PIL import Image


    try:
        uvicorn_logger.info("Starting OCR warmup...")

        # 1. 小さなダミー画像を作成 (32x32 の白画像)
        img = Image.new("RGB", (32, 32), (255, 255, 255))
        buf = BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        dummy_bytes = buf.getvalue()

        # 2. フルパイプラインを一度通す
        start = perf_counter()
        lines = ocr_engine.run(dummy_bytes)
        elapsed_ms = int((perf_counter() - start) * 1000)

        uvicorn_logger.info(
            "OCR warmup done. lines=%d, elapsed_ms=%d",
            len(lines),
            elapsed_ms,
        )
    except Exception:
        # ここでコケる = そもそもこのコンテナは本番に出せない
        uvicorn_logger.exception("OCR warmup failed on startup")
        # 本番運用ならここで raise してコンテナごと落とす方が安全寄り
        # 開発中だけ握りつぶしたいならコメントアウト
        raise


# ==============================
# シンプルなヘルスチェック
# ==============================

@app.get("/health")
async def health() -> Dict[str, Any]:
    """
    Liveness / Readiness チェック用の軽量エンドポイント。
    """
    return {
        "status": "ok",
        "version": APP_VERSION,
        "git_rev": GIT_REV,
        "env": APP_ENV,
    }


# ==============================
# OCR エンドポイント
# ==============================

@app.post("/ocr")
def ocr_endpoint(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="file must be an image")

    image_bytes = file.file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="empty file")

    start = perf_counter()

    try:
        lines: List[Dict[str, Any]] = ocr_engine.run(image_bytes)
    except Exception as e:
        # 常にサーバ側ログにはスタックトレースを残す
        logger.exception("OCR processing failed")
        traceback.print_exc()

        if DEBUG:
            # デバッグ時は例外情報をクライアントにも返す
            raise HTTPException(
                status_code=500,
                detail=f"OCR failed: {repr(e)}",
            )
        else:
            # 本番運用時は汎用的なメッセージのみ
            raise HTTPException(
                status_code=500,
                detail="OCR failed",
            )

    elapsed_ms = int((perf_counter() - start) * 1000)

    plain_text = "\n".join(line["text"] for line in lines)

    response_body: Dict[str, Any] = {
        "plain_text": plain_text,
        "lines": lines,
        "meta": {
            "processing_time_ms": elapsed_ms,
        },
    }

    return JSONResponse(content=response_body)
