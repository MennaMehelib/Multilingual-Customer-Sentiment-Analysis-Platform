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
    


import re
import urllib.parse
import urllib.request
import json


def extract_youtube_video_id(url_or_id: str):
    if not url_or_id:
        return None
    value = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    patterns = [
        r"(?:v=|/v/|/embed/|/shorts/)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            return match.group(1)
    return None


def fetch_youtube_comments(video_id: str, api_key: str, max_comments: int = 100):
    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        batch_size = min(100, max_comments - len(comments))
        params = {
            "part": "snippet",
            "videoId": video_id,
            "key": api_key.strip(),
            "maxResults": batch_size,
            "textFormat": "plainText",
        }
        if next_page_token:
            params["pageToken"] = next_page_token

        url = "https://www.googleapis.com/youtube/v3/commentThreads?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))

        for item in data.get("items", []):
            top_comment = item["snippet"]["topLevelComment"]["snippet"]
            text = (top_comment.get("textDisplay") or "").strip()
            if text:
                comments.append({
                    "author": top_comment.get("authorDisplayName", "Unknown"),
                    "published_at": (top_comment.get("publishedAt") or "")[:10],
                    "likes": top_comment.get("likeCount", 0),
                    "text": text,
                })
                if len(comments) >= max_comments:
                    break

        next_page_token = data.get("nextPageToken")
        if not next_page_token:
            break

    return comments