ARG APP_VERSION=0.1.3

FROM python:3.10-slim

ENV APP_VERSION=${APP_VERSION} \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# 1. ランタイムとビルドに必要なライブラリ
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        # ランタイムライブラリ
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        poppler-utils \
        # ビルドツール（PaddlePaddleのインストールに必要）
        # build-essential \
        # gcc \
        # g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

RUN python -m venv $VIRTUAL_ENV && \
    pip install --upgrade pip

COPY requirements.txt .

# 1. 先に paddlepaddle を専用 index から
RUN pip install --no-cache-dir \
    -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ \
    "paddlepaddle==3.2.0"

# 2. そのあとで doc-parser 付き PaddleOCR 他を入れる
RUN pip install --no-cache-dir -r requirements.txt

# 3. アプリ用ユーザー作成
RUN useradd -m -d /home/appuser appuser && \
    chown -R appuser:appuser /app

# appuser に切り替えて、appuser の HOME にモデルDL
USER appuser
ENV HOME=/home/appuser
WORKDIR /app

# ★ ここで一度だけモデルをダウンロードさせる（ビルド時）
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(ocr_version='PP-OCRv5',lang='japan',text_detection_model_name='PP-OCRv5_mobile_det',text_recognition_model_name='PP-OCRv5_mobile_rec',use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,device='cpu',cpu_threads=4)"

COPY --chown=appuser:appuser . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]