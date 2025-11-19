from typing import List, Dict, Any
from io import BytesIO
from time import perf_counter

import logging
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR

# ============================================================
# Logging 設定
# ============================================================
DEBUG: bool = False

logger = logging.getLogger("app.ocr_engine")
if not logger.handlers:
    logging.basicConfig(
        level=logging.DEBUG if DEBUG else logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )
else:
    logger.setLevel(logging.DEBUG if DEBUG else logging.INFO)


class OCREngine:
    """
    PaddleOCR 3.x 専用のシンプルなラッパー。

    self.ocr.ocr(np_img) の戻り:
        result: list
          first = result[0]
            first["rec_texts"]  : List[str]
            first["rec_scores"] : List[float]
            first["rec_polys"]  : List[poly] or
                                  first["dt_polys"] / first["rec_boxes"]

    """

    def __init__(self, lang: str = "japan") -> None:
        logger.info("Initializing PaddleOCR(lang=%s, use_angle_cls=False)", lang)
        self.ocr = PaddleOCR(
            ocr_version="PP-OCRv5",
            lang=lang,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu",
            cpu_threads=4,        # CPUコア数に合わせて
        )

    def _get_from_first(self, first: Any, key: str, default=None):
        """
        OCRResult を dict ライクに扱って key を取得するヘルパー。
        """
        # dict の場合
        if isinstance(first, dict):
            return first.get(key, default)

        # dict ライクオブジェクト（.get を持つ）
        if hasattr(first, "get"):
            try:
                return first.get(key, default)  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001
                logger.debug("first.get(%r) failed: %r", key, e)

        # 属性として持っている場合
        if hasattr(first, key):
            return getattr(first, key)

        return default

    def _resize_if_too_large(self, pil_img: Image.Image, max_side: int = 2000) -> Image.Image:
        w, h = pil_img.size
        longest = max(w, h)
        if longest <= max_side:
            return pil_img

        scale = max_side / float(longest)
        new_w = int(w * scale)
        new_h = int(h * scale)
        logger.info("Resize image from (%d, %d) to (%d, %d)", w, h, new_w, new_h)
        return pil_img.resize((new_w, new_h), Image.BILINEAR)

    def run(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        """
        画像(bytes)を受け取り、行ごとのOCR結果を返す。

        戻り値:
            [
                {
                    "text": str,
                    "bbox": list,        # ポリゴン or box
                    "confidence": float,
                },
                ...
            ]
        """
        t0 = perf_counter()
        # bytes -> PIL Image -> numpy.ndarray (RGB)
        try:
            pil_img = Image.open(BytesIO(image_bytes)).convert("RGB")
            pil_img = self._resize_if_too_large(pil_img, max_side=1080)
        except Exception as e:  # noqa: BLE001
            logger.exception("Failed to open image from bytes: %r", e)
            raise

        np_img = np.array(pil_img)
        t1 = perf_counter()

        logger.info(
            "Running PaddleOCR on image: shape=%s dtype=%s",
            np_img.shape,
            np_img.dtype,
        )
        logger.info("OCR: image decode ms=%d", int((t1 - t0) * 1000))

        # PaddleOCR 3.x: numpy.ndarray を渡す
        result = self.ocr.ocr(np_img)

        t2 = perf_counter()
        logger.info("OCR: self.ocr.ocr() ms=%d", int((t2 - t1) * 1000))

        logger.debug("Raw OCR result type: %s", type(result))
        logger.debug("Raw OCR result repr (truncated): %r", result)

        # 結果が list/tuple で 1件以上ある前提
        if not isinstance(result, (list, tuple)) or not result:
            logger.warning("PaddleOCR.ocr() returned empty or non-sequence result")
            return []

        first = result[0]
        logger.debug("first type: %s", type(first))
        logger.debug("first repr (truncated): %r", first)

        # rec_* 系を取得
        texts = self._get_from_first(first, "rec_texts") or []
        scores = self._get_from_first(first, "rec_scores") or []
        polys = (
            self._get_from_first(first, "rec_polys")
            or self._get_from_first(first, "dt_polys")
            or self._get_from_first(first, "rec_boxes")
            or []
        )

        logger.debug(
            "len(rec_texts)=%d, type=%s",
            len(texts) if hasattr(texts, "__len__") else -1,
            type(texts),
        )
        logger.debug(
            "len(rec_scores)=%s, type=%s",
            len(scores) if hasattr(scores, "__len__") else "n/a",
            type(scores),
        )
        logger.debug(
            "len(polys)=%s, type=%s",
            len(polys) if hasattr(polys, "__len__") else "n/a",
            type(polys),
        )

        lines: List[Dict[str, Any]] = []

        for i, text in enumerate(texts):
            logger.debug("---- line index %d ----", i)
            logger.debug("raw text[%d]=%r", i, text)

            if not text:
                logger.debug("text[%d] is empty, skip", i)
                continue

            # bbox
            bbox: Any = []
            if hasattr(polys, "__len__") and len(polys) > i:
                poly_i = polys[i]
                logger.debug("raw poly[%d] type=%s value=%r", i, type(poly_i), poly_i)
                if hasattr(poly_i, "tolist"):
                    bbox = poly_i.tolist()
                else:
                    bbox = poly_i
            else:
                logger.debug("no poly for index %d", i)

            # confidence
            conf: float = 0.0
            if hasattr(scores, "__len__") and len(scores) > i:
                score_val = scores[i]
                logger.debug("raw score[%d]=%r", i, score_val)
                try:
                    conf = float(score_val)
                except (TypeError, ValueError):
                    logger.debug(
                        "score[%d] could not be converted to float, fallback 0.0",
                        i,
                    )
                    conf = 0.0
            else:
                logger.debug("no score for index %d", i)

            line = {
                "text": text,
                "bbox": bbox,
                "confidence": conf,
            }
            logger.debug("parsed line[%d]=%r", i, line)
            lines.append(line)

        logger.info("Total parsed lines: %d", len(lines))
        if not lines:
            logger.warning("No lines parsed from OCRResult.")

        return lines


ocr_engine = OCREngine()
