import re
from langdetect import detect, DetectorFactory, LangDetectException

DetectorFactory.seed = 0

def detect_language(text):
    try:
        # Check for Chinese characters without Korean Hangul
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", text))
        has_hangul = bool(re.search(r"[\uac00-\ud7af]", text))
        if has_cjk and not has_hangul:
            return "zh-cn"

        lang_code = detect(text)
        return lang_code
    except LangDetectException:
        return "unknown"