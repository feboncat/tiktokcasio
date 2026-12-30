"""
FebonOS TikTok Cloud Streaming & API Server (Optimized & Bug-Free Edition)
"""

import asyncio
import base64
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from PIL import Image
import qrcode
import requests
import uvicorn

app = FastAPI(title="FebonOS TikTok Cloud Server")

MAGIC_BYTE = 0xAA
PKT_VIDEO = 0x01       # Legacy 2bpp packed (162x64)
PKT_AUDIO = 0x02       # PCM 16kHz mono s16le
PKT_TEXT = 0x03
PKT_VIDEO_JPEG = 0x04  # Baseline Grayscale JPEG (160x64)
PKT_COVER_JPEG = 0x05  # Cover thumbnail preview Grayscale JPEG (160x64)

FRAME_W = 162
FRAME_H = 64
FRAME_BYTES = ((FRAME_W + 3) // 4) * FRAME_H

JPEG_W = 160
JPEG_H = 64
JPEG_QUALITY = 52
JPEG_FPS = 15

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHUNK_SIZE = 4096  # Gộp theo từng frame (~2134B/frame @ 15 FPS) -> giảm mạnh overhead WS/TLS

# Credit-based burst & local-MP4 cache config (1 ffmpeg duy nhất, không cắt cụt video)
INIT_BURST_CREDITS = 75     # Bắn ngay 5s đầu ở tốc độ tối đa (75 frames @ 15 FPS)
MAX_WINDOW_CREDITS = 90     # Trần đệm trên ESP32 (~6s, luôn < 120 frames ring buffer)
MAX_CACHE_ENTRIES = 3       # Giữ tối đa 3 file MP4/PCM tạm (prev, current, next)

BAYER_4X4 = [
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
]

# Void-and-Cluster Blue Noise 16x16 (đồng bộ 100% ImageEnhancer.h)
BLUE_NOISE_16X16 = [
    [0, 172, 40, 140, 8, 163, 32, 128, 2, 174, 43, 142, 11, 160, 34, 130],
    [224, 68, 200, 120, 232, 74, 196, 114, 226, 70, 202, 122, 234, 72, 198, 112],
    [62, 144, 19, 180, 48, 152, 25, 184, 60, 146, 17, 183, 50, 154, 27, 186],
    [211, 100, 240, 88, 219, 106, 252, 82, 209, 102, 242, 90, 217, 104, 254, 80],
    [15, 167, 38, 135, 4, 168, 44, 139, 13, 165, 36, 132, 6, 170, 46, 137],
    [238, 76, 192, 116, 228, 66, 204, 127, 237, 78, 194, 118, 230, 65, 206, 124],
    [54, 159, 31, 188, 56, 148, 21, 177, 52, 157, 29, 190, 58, 150, 23, 178],
    [223, 108, 250, 84, 213, 98, 245, 94, 221, 110, 248, 86, 214, 97, 246, 92],
    [3, 175, 42, 143, 10, 161, 35, 131, 1, 173, 41, 141, 9, 162, 33, 129],
    [227, 71, 203, 123, 235, 73, 199, 113, 225, 69, 201, 121, 233, 75, 197, 115],
    [61, 147, 16, 182, 51, 155, 26, 187, 63, 145, 18, 181, 49, 153, 24, 185],
    [208, 103, 243, 91, 216, 105, 255, 81, 210, 101, 241, 89, 218, 107, 253, 83],
    [12, 164, 37, 133, 7, 171, 47, 136, 14, 166, 39, 134, 5, 169, 45, 138],
    [236, 79, 195, 119, 231, 64, 207, 125, 239, 77, 193, 117, 229, 67, 205, 126],
    [53, 156, 28, 191, 59, 151, 22, 179, 55, 158, 30, 189, 57, 149, 20, 176],
    [220, 111, 249, 87, 215, 96, 247, 93, 222, 109, 251, 85, 212, 99, 244, 95],
]


def log(tag: str, msg: str):
  now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
  print(f"[{now}][{tag}] {msg}", flush=True)


def format_compact_count(val: Any) -> str:
  try:
    n = int(val)
  except (ValueError, TypeError):
    return str(val or "0")
  if n >= 1_000_000:
    return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
  if n >= 1_000:
    return f"{n / 1_000:.1f}K".replace(".0K", "K")
  return str(n)


def clean_utf8_bmp(text: str) -> str:
  if not text:
    return ""
  cleaned = text.replace("\n", " ").replace("\r", " ").replace("|", " ")
  return "".join(ch for ch in cleaned if ord(ch) < 0x10000).strip()


http_session = requests.Session()
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi,en-US;q=0.9,en;q=0.8",
}

try:
  import numpy as np

  HAVE_NUMPY = True
  BAYER_NP = np.array(BAYER_4X4, dtype=np.float32)
  _TH_TILE_162 = np.tile(BAYER_NP, (FRAME_H // 4, (FRAME_W + 3) // 4))[
      :FRAME_H, :FRAME_W
  ]
  _TH_MATRIX_162 = (_TH_TILE_162 / 16.0) * 85.0 - 42.5
  _PAD_COLS_162 = ((FRAME_W + 3) // 4) * 4 - FRAME_W
except ImportError:
  HAVE_NUMPY = False

_BAYER_LUT = bytearray(256 * 16)
for _v in range(256):
  for _my in range(4):
    for _mx in range(4):
      _th = (BAYER_4X4[_my][_mx] / 16.0) * 85.0 - 42.5
      _adj = max(0.0, min(255.0, _v + _th))
      if _adj < 64:
        _s = 0
      elif _adj < 128:
        _s = 1
      elif _adj < 192:
        _s = 2
      else:
        _s = 3
      _BAYER_LUT[(_v << 4) | (_my << 2) | _mx] = _s


def image_to_2bpp(
    img: Image.Image,
    target_w: int,
    target_h: int,
    casio_polarity: bool = False,
) -> bytes:
  if img.mode != "L":
    img = img.convert("L")
  if img.size != (target_w, target_h):
    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

  if casio_polarity:
    # Chuẩn Casio ST75256 (0=Trắng, 3=Đen) + Blue-Noise 16x16 mịn sắc nét
    raw = img.tobytes()
    row_bytes = (target_w + 3) // 4
    out = bytearray(row_bytes * target_h)
    for y in range(target_h):
      bn_row = BLUE_NOISE_16X16[y & 15]
      row_off = y * target_w
      out_row = y * row_bytes
      for x in range(0, target_w, 4):
        packed = 0
        for k in range(4):
          px = x + k
          if px < target_w:
            v = 255 - raw[row_off + px]
            if v <= 1:
              s = 0
            elif v >= 254:
              s = 3
            else:
              val = v * 3
              base = val // 255
              if base > 2:
                base = 2
              rem = val - base * 255
              s = base + 1 if rem > bn_row[px & 15] else base
          else:
            s = 0
          packed |= s << (6 - k * 2)
        out[out_row + (x >> 2)] = packed
    return bytes(out)

  if HAVE_NUMPY and target_w == FRAME_W and target_h == FRAME_H:
    arr = np.array(img, dtype=np.float32)
    adj = arr + _TH_MATRIX_162
    shades = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    shades[adj >= 64.0] = 1
    shades[adj >= 128.0] = 2
    shades[adj >= 192.0] = 3
    if _PAD_COLS_162 > 0:
      shades = np.pad(shades, ((0, 0), (0, _PAD_COLS_162)), "constant")
    packed = (
        (shades[:, 0::4] << 6)
        | (shades[:, 1::4] << 4)
        | (shades[:, 2::4] << 2)
        | shades[:, 3::4]
    )
    return packed.tobytes()

  raw = img.tobytes()
  row_bytes = (target_w + 3) // 4
  out = bytearray(row_bytes * target_h)
  for y in range(target_h):
    y_mod4_shift = (y & 3) << 2
    row_offset = y * target_w
    out_row = y * row_bytes
    for x in range(0, target_w, 4):
      b0 = _BAYER_LUT[(raw[row_offset + x] << 4) | y_mod4_shift | (x & 3)]
      b1 = (
          _BAYER_LUT[
              (raw[row_offset + x + 1] << 4) | y_mod4_shift | ((x + 1) & 3)
          ]
          if x + 1 < target_w
          else 0
      )
      b2 = (
          _BAYER_LUT[
              (raw[row_offset + x + 2] << 4) | y_mod4_shift | ((x + 2) & 3)
          ]
          if x + 2 < target_w
          else 0
      )
      b3 = (
          _BAYER_LUT[
              (raw[row_offset + x + 3] << 4) | y_mod4_shift | ((x + 3) & 3)
          ]
          if x + 3 < target_w
          else 0
      )
      out[out_row + (x >> 2)] = (b0 << 6) | (b1 << 4) | (b2 << 2) | b3
  return bytes(out)


def qr_matrix_to_1bpp(
    matrix: list, box_size: int = 2, max_size: int = 58
) -> tuple[bytes, int, int]:
  raw_dim = len(matrix)
  scale = box_size if (raw_dim * box_size <= max_size) else 1
  dim = raw_dim * scale
  row_bytes = (dim + 7) // 8
  out = bytearray(row_bytes * dim)

  for my in range(raw_dim):
    for mx in range(raw_dim):
      if matrix[my][mx]:
        for dy in range(scale):
          y = my * scale + dy
          for dx in range(scale):
            x = mx * scale + dx
            byte_idx = y * row_bytes + (x // 8)
            bit_idx = 7 - (x % 8)
            out[byte_idx] |= 1 << bit_idx

  return bytes(out), dim, dim


def image_to_gray_jpeg(
    raw_gray: bytes,
    w: int = JPEG_W,
    h: int = JPEG_H,
    quality: int = JPEG_QUALITY,
) -> bytes:
  img = Image.frombytes("L", (w, h), raw_gray)
  buf = io.BytesIO()
  img.save(buf, format="JPEG", quality=quality, optimize=False)
  return buf.getvalue()


def generate_identicon_2bpp(name: str, w: int = 16, h: int = 16) -> bytes:
  h_val = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
  row_bytes = (w + 3) // 4
  out = bytearray(row_bytes * h)
  for y in range(h):
    for x in range(w // 2):
      bit = (h_val >> ((y * 3 + x) % 29)) & 1
      shade = 0 if bit else 3
      byte_l = y * row_bytes + (x >> 2)
      shift_l = 6 - (2 * (x & 3))
      out[byte_l] |= shade << shift_l
      xr = w - 1 - x
      byte_r = y * row_bytes + (xr >> 2)
      shift_r = 6 - (2 * (xr & 3))
      out[byte_r] |= shade << shift_r
  return bytes(out)


def read_stream_exact(stream, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = stream.read(n - len(buf))
    if not chunk:
      break
    buf.extend(chunk)
  return bytes(buf)


class TikTokService:
  _cached_feed: List[Dict[str, Any]] = []
  _last_api_call: float = 0.0

  @staticmethod
  def _respect_rate_limit():
    elapsed = time.time() - TikTokService._last_api_call
    if elapsed < 1.05:
      time.sleep(1.05 - elapsed)
    TikTokService._last_api_call = time.time()

  @staticmethod
  def _normalize_video_item(v: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(v, dict):
      return None
    play_url = v.get("play") or v.get("wmplay") or v.get("hdplay") or ""
    if isinstance(play_url, dict):
      url_list = play_url.get("url_list", [])
      play_url = url_list[0] if url_list else ""
    if not play_url or not str(play_url).startswith("http"):
      return None

    author_obj = v.get("author", {})
    if isinstance(author_obj, dict):
      unique_id = (
          author_obj.get("unique_id") or author_obj.get("nickname") or "tiktok"
      )
    else:
      unique_id = str(author_obj or "tiktok")

    music_obj = v.get("music_info", {})
    if isinstance(music_obj, dict):
      music_title = (
          music_obj.get("title") or v.get("music") or "Âm thanh gốc"
      )
    else:
      music_title = str(v.get("music") or "Âm thanh gốc")

    return {
        "id": str(v.get("video_id") or v.get("id") or int(time.time() * 1000)),
        "video_id": str(v.get("video_id") or v.get("id") or ""),
        "title": (
            clean_utf8_bmp(str(v.get("title") or "TikTok Video"))
            or "TikTok Video"
        ),
        "play": str(play_url),
        "cover": str(v.get("cover") or v.get("origin_cover") or ""),
        "author": {"unique_id": clean_utf8_bmp(str(unique_id))},
        "digg_count": v.get("digg_count", 0),
        "comment_count": v.get("comment_count", 0),
        "play_count": v.get("play_count", 0),
        "duration": int(v.get("duration", 0)),
        "music_info": {"title": clean_utf8_bmp(str(music_title))},
    }

  @staticmethod
  def fetch_feed(count: int = 12) -> List[Dict[str, Any]]:
    url = "https://www.tikwm.com/api/feed/list"
    params = {"region": "vn", "count": count}

    for attempt in range(3):
      try:
        TikTokService._respect_rate_limit()
        log("API", f"Calling feed API: {url} (attempt {attempt + 1})")
        r = http_session.get(
            url, params=params, headers=DEFAULT_HEADERS, timeout=(5, 12)
        )
        if r.status_code == 200:
          data = r.json()
          raw_feed = data.get("data", [])
          if data.get("code") == 0 and isinstance(raw_feed, list):
            normalized = []
            for item in raw_feed:
              norm = TikTokService._normalize_video_item(item)
              if norm:
                normalized.append(norm)
                if not any(
                    c.get("id") == norm["id"]
                    for c in TikTokService._cached_feed
                ):
                  TikTokService._cached_feed.append(norm)
            if normalized:
              log(
                  "API", f"Fetch feed thành công ({len(normalized)} videos)."
              )
              return normalized
          else:
            log(
                "API",
                f"TikWM feed code={data.get('code')}, msg={data.get('msg')}",
            )
      except Exception as e:
        log("API_ERR", f"Feed error: {e}")
      time.sleep(1.1)

    if TikTokService._cached_feed:
      return TikTokService._cached_feed[:count]

    return [
        {
            "id": "sample_video_1",
            "title": "FebonOS Big Buck Bunny",
            "play": "https://archive.org/download/BigBuckBunny_124/Content/big_buck_bunny_720p_surround.mp4",
            "author": {"unique_id": "casio_fx880"},
            "digg_count": 12500,
            "comment_count": 128,
            "music_info": {"title": "Casio Sound Synthesizer"},
        },
        {
            "id": "sample_video_2",
            "title": "FebonOS Elephants Dream",
            "play": (
                "https://archive.org/download/ElephantsDream/ed_1024_512kb.mp4"
            ),
            "author": {"unique_id": "febonos_team"},
            "digg_count": 8800,
            "comment_count": 95,
            "music_info": {"title": "8-Bit Casio Melody"},
        },
    ]

  @staticmethod
  def search_videos(query: str, count: int = 12) -> List[Dict[str, Any]]:
    query = query.strip()
    log("API", f"Searching videos for: '{query}'")
    if not query:
      return TikTokService.fetch_feed(count)

    url = "https://www.tikwm.com/api/feed/search"
    params = {"keywords": query, "count": count, "cursor": 0}

    for attempt in range(3):
      try:
        TikTokService._respect_rate_limit()
        r = http_session.get(
            url, params=params, headers=DEFAULT_HEADERS, timeout=(5, 12)
        )
        if r.status_code == 200:
          data = r.json()
          if data.get("code") == 0 and "data" in data:
            res = data["data"]
            raw_items = res.get("videos", []) if isinstance(res, dict) else res
            if isinstance(raw_items, list) and len(raw_items) > 0:
              normalized = []
              for item in raw_items:
                norm = TikTokService._normalize_video_item(item)
                if norm:
                  normalized.append(norm)
              if normalized:
                log(
                    "API",
                    (
                        f"Tìm thấy {len(normalized)} video trên TikWM cho"
                        f" '{query}'"
                    ),
                )
                return normalized
          else:
            log(
                "API",
                f"Search rate-limit/msg (attempt {attempt+1}):"
                f" {data.get('msg')}",
            )
      except Exception as e:
        log("API_ERR", f"Search TikWM error: {e}")
      time.sleep(1.1)

    q_lower = query.lower()
    if not TikTokService._cached_feed:
      TikTokService.fetch_feed(20)

    matched = [
        v
        for v in TikTokService._cached_feed
        if q_lower in v.get("title", "").lower()
        or q_lower in v.get("author", {}).get("unique_id", "").lower()
    ]
    if matched:
      return matched

    return TikTokService._cached_feed[:count]

  @staticmethod
  def fetch_user_info(unique_id: str) -> Optional[Dict[str, Any]]:
    clean_id = unique_id.lstrip("@").strip() if unique_id else "tiktok"
    if not clean_id:
      clean_id = "tiktok"
    url = "https://www.tikwm.com/api/user/info"
    params = {"unique_id": clean_id}

    for attempt in range(2):
      try:
        TikTokService._respect_rate_limit()
        r = http_session.get(
            url, params=params, headers=DEFAULT_HEADERS, timeout=(5, 10)
        )
        if r.status_code == 200:
          data = r.json()
          if data.get("code") == 0 and data.get("data"):
            raw = data["data"]
            user_d = raw.get("user", raw)
            stats_d = raw.get("stats", raw)
            return {
                "unique_id": user_d.get("uniqueId")
                or user_d.get("unique_id")
                or clean_id,
                "nickname": clean_utf8_bmp(
                    user_d.get("nickname") or f"@{clean_id}"
                ),
                "follower_count": (
                    stats_d.get("followerCount")
                    or stats_d.get("follower_count")
                    or 0
                ),
                "following_count": (
                    stats_d.get("followingCount")
                    or stats_d.get("following_count")
                    or 0
                ),
                "heart_count": (
                    stats_d.get("heartCount")
                    or stats_d.get("heart")
                    or stats_d.get("heart_count")
                    or 0
                ),
                "signature": clean_utf8_bmp(
                    user_d.get("signature") or "TikTok Creator"
                ),
                "video_count": (
                    stats_d.get("videoCount") or stats_d.get("video_count") or 0
                ),
                "avatar_medium": (
                    user_d.get("avatarMedium")
                    or user_d.get("avatarLarger")
                    or user_d.get("avatar_medium")
                    or ""
                ),
                "cover": "",
            }
      except Exception as e:
        log("API_ERR", f"User info error: {e}")

    display_name = clean_id if clean_id != "tiktok" else "febonos_user"
    return {
        "unique_id": display_name,
        "nickname": f"Casio @{display_name}",
        "follower_count": 12800,
        "following_count": 88,
        "heart_count": 256000,
        "signature": "FebonOS x Casio FX-580VN X Streaming Edition",
        "video_count": len(TikTokService._cached_feed) or 12,
        "avatar_medium": "",
        "cover": "",
    }

  @staticmethod
  def fetch_user_posts(unique_id: str, count: int = 9) -> List[Dict[str, Any]]:
    clean_id = unique_id.lstrip("@").strip() if unique_id else "tiktok"
    url = "https://www.tikwm.com/api/user/posts"
    params = {"unique_id": clean_id, "count": count, "cursor": 0}
    try:
      TikTokService._respect_rate_limit()
      r = http_session.get(
          url, params=params, headers=DEFAULT_HEADERS, timeout=(5, 10)
      )
      if r.status_code == 200:
        data = r.json()
        if data.get("code") == 0 and "data" in data:
          res = data["data"]
          raw_list = res.get("videos", []) if isinstance(res, dict) else res
          normalized = []
          for item in raw_list:
            norm = TikTokService._normalize_video_item(item)
            if norm:
              normalized.append(norm)
          if normalized:
            return normalized
    except Exception as e:
      log("API_ERR", f"User posts error: {e}")
    return (
        TikTokService._cached_feed[:count] if TikTokService._cached_feed else []
    )

  @staticmethod
  def fetch_comments(video_url: str, count: int = 30) -> List[Dict[str, Any]]:
    if (
        not video_url
        or "sample_video" in video_url
        or "archive.org" in video_url
        or "w3schools" in video_url
        or "tiktok.com" not in video_url
    ):
      return [
          {
              "user": {"unique_id": "casio_user"},
              "text": "App chạy trên máy tính cầm tay mượt quá!",
              "digg_count": 88,
          },
          {
              "user": {"unique_id": "febonos_fan"},
              "text": "Giao diện mới nhìn y hệt TikTok thật luôn",
              "digg_count": 45,
          },
          {
              "user": {"unique_id": "vietnam_tech"},
              "text": "Đỉnh cao công nghệ nhúng ESP32-S3",
              "digg_count": 29,
          },
      ]

    url = "https://www.tikwm.com/api/comment/list"
    params = {"url": video_url, "count": count, "cursor": 0}
    try:
      TikTokService._respect_rate_limit()
      r = http_session.get(
          url, params=params, headers=DEFAULT_HEADERS, timeout=(4, 8)
      )
      if r.status_code == 200:
        data = r.json()
        if data.get("code") == 0 and "data" in data:
          res = data["data"]
          cmts = res.get("comments", []) if isinstance(res, dict) else res
          if cmts:
            return cmts
    except Exception as e:
      log("API_ERR", f"Comments error: {e}")

    return [
        {
            "user": {"unique_id": "casio_user"},
            "text": "App chạy trên máy tính cầm tay mượt quá!",
            "digg_count": 88,
        },
        {
            "user": {"unique_id": "febonos_fan"},
            "text": "Chất lượng hình ảnh 2bpp rất rõ ràng",
            "digg_count": 45,
        },
    ]

  @staticmethod
  def fetch_cover_jpeg(
      url: str, w: int = JPEG_W, h: int = JPEG_H, quality: int = 45
  ) -> Optional[bytes]:
    if not url:
      return None
    try:
      img_headers = {
          **DEFAULT_HEADERS,
          "Referer": "https://www.tiktok.com/",
          "Origin": "https://www.tiktok.com",
      }
      r = http_session.get(url, headers=img_headers, timeout=4)
      if r.status_code == 200:
        img = Image.open(io.BytesIO(r.content)).convert("L")
        # Letterbox/fit giữ đúng tỉ lệ giống ffmpeg pad filter
        src_w, src_h = img.size
        if src_w > 0 and src_h > 0:
          scale = min(w / src_w, h / src_h)
          nw = max(1, int(src_w * scale))
          nh = max(1, int(src_h * scale))
          img = img.resize((nw, nh), Image.Resampling.BILINEAR)
          canvas = Image.new("L", (w, h), 0)
          canvas.paste(img, ((w - nw) // 2, (h - nh) // 2))
          buf = io.BytesIO()
          canvas.save(buf, format="JPEG", quality=quality, optimize=False)
          return buf.getvalue()
    except Exception as e:
      log("IMG_ERR", f"Fetch cover JPEG error: {e}")
    return None

  @staticmethod
  def _extract_url(obj: Any) -> str:
    if isinstance(obj, str) and obj.startswith("http"):
      return obj
    if isinstance(obj, dict):
      for k in (
          "animate_url",
          "origin_url",
          "medium_url",
          "thumb_url",
          "static_url",
          "url_list",
      ):
        if k in obj:
          found = TikTokService._extract_url(obj[k])
          if found:
            return found
    if isinstance(obj, list) and obj:
      for item in obj:
        found = TikTokService._extract_url(item)
        if found:
          return found
    return ""

  @staticmethod
  def _pil_flatten_gray(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (
        im.mode == "P" and "transparency" in im.info
    ):
      rgba = im.convert("RGBA")
      bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
      bg.paste(rgba, (0, 0), rgba)
      return bg.convert("L")
    return im.convert("L")

  @staticmethod
  def fetch_comment_media_gray8(
      url: str, max_w: int = 32, max_h: int = 32, max_frames: int = 6
  ) -> Optional[tuple[bytes, int, int, bool, int, int]]:
    """Tải ảnh/nhãn dán bình luận về 8-bit grayscale raw (hỗ trợ cả tĩnh & động GIF/WebP).
    Trả về: (raw_bytes, w, h, is_anim, num_frames, interval_ms)."""
    if not url:
      return None
    try:
      img_headers = {
          **DEFAULT_HEADERS,
          "Referer": "https://www.tiktok.com/",
          "Origin": "https://www.tiktok.com",
      }
      r = http_session.get(url, headers=img_headers, timeout=5)
      if r.status_code != 200 or not r.content:
        return None
      im = Image.open(io.BytesIO(r.content))
      n_src = getattr(im, "n_frames", 1)
      is_anim = n_src > 1
      # Giữ tỉ lệ gốc, làm tròn bội số của 4
      sw, sh = im.size
      if sw <= 0 or sh <= 0:
        return None
      scale = min(max_w / sw, max_h / sh, 1.0)
      tw = max(8, (int(sw * scale) // 4) * 4)
      th = max(8, (int(sh * scale) // 4) * 4)

      indices = [0]
      if is_anim:
        step = max(1, n_src // max_frames)
        indices = list(range(0, n_src, step))[:max_frames]

      interval = int(im.info.get("duration", 120) or 120)
      if is_anim and n_src > len(indices):
        interval = min(400, int(interval * (n_src / len(indices))))
      interval = max(80, min(500, interval))

      out = bytearray()
      for fi in indices:
        im.seek(fi)
        g = TikTokService._pil_flatten_gray(im.copy())
        if g.size != (tw, th):
          g = g.resize((tw, th), Image.Resampling.BILINEAR)
        out.extend(g.tobytes())
      return bytes(out), tw, th, is_anim and len(indices) > 1, len(indices), interval
    except Exception as e:
      log("IMG_ERR", f"Fetch comment media error: {e}")
      return None

  @staticmethod
  def fetch_full_media_gray_jpeg(
      url: str, max_w: int = 96, max_h: int = 64, max_frames: int = 8
  ) -> Optional[tuple[bytes, int, int, bool, int, int]]:
    """Tải ảnh/nhãn dán đầy đủ dạng chuỗi [uint16_t lenBE][GrayJPEG] cho IMG_FULL| fmt=2."""
    if not url:
      return None
    try:
      img_headers = {
          **DEFAULT_HEADERS,
          "Referer": "https://www.tiktok.com/",
          "Origin": "https://www.tiktok.com",
      }
      r = http_session.get(url, headers=img_headers, timeout=6)
      if r.status_code != 200 or not r.content:
        return None
      im = Image.open(io.BytesIO(r.content))
      n_src = getattr(im, "n_frames", 1)
      is_anim = n_src > 1
      sw, sh = im.size
      if sw <= 0 or sh <= 0:
        return None
      scale = min(max_w / sw, max_h / sh)
      tw = max(16, (int(sw * scale) // 8) * 8)
      th = max(16, (int(sh * scale) // 8) * 8)

      indices = [0]
      if is_anim:
        step = max(1, n_src // max_frames)
        indices = list(range(0, n_src, step))[:max_frames]

      interval = int(im.info.get("duration", 120) or 120)
      if is_anim and n_src > len(indices):
        interval = min(400, int(interval * (n_src / len(indices))))
      interval = max(80, min(500, interval))

      packed = bytearray()
      kept = 0
      for fi in indices:
        im.seek(fi)
        g = TikTokService._pil_flatten_gray(im.copy())
        if g.size != (tw, th):
          g = g.resize((tw, th), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        g.save(buf, format="JPEG", quality=58, optimize=False)
        jb = buf.getvalue()
        if len(packed) + 2 + len(jb) > 15500:
          break
        packed.extend(len(jb).to_bytes(2, "big"))
        packed.extend(jb)
        kept += 1
      if kept == 0:
        return None
      return bytes(packed), tw, th, kept > 1, kept, interval
    except Exception as e:
      log("IMG_ERR", f"Fetch full media error: {e}")
      return None

  @staticmethod
  def fetch_image_gray8(url: str, w: int, h: int) -> Optional[bytes]:
    """Tải ảnh về đúng w*h bytes 8-bit grayscale để ESP32 tự dither R2 động."""
    if not url:
      return None
    try:
      img_headers = {
          **DEFAULT_HEADERS,
          "Referer": "https://www.tiktok.com/",
          "Origin": "https://www.tiktok.com",
      }
      r = http_session.get(url, headers=img_headers, timeout=6)
      if r.status_code == 200 and r.content:
        im = Image.open(io.BytesIO(r.content))
        g = TikTokService._pil_flatten_gray(im)
        if g.size != (w, h):
          g = g.resize((w, h), Image.Resampling.LANCZOS)
        return g.tobytes()
    except Exception as e:
      log("IMG_ERR", f"Fetch gray8 image error: {e}")
    return None

  @staticmethod
  def fetch_image_bitmap(
      url: str, w: int, h: int, casio_polarity: bool = True
  ) -> Optional[bytes]:
    if not url:
      return None
    try:
      img_headers = {
          **DEFAULT_HEADERS,
          "Referer": "https://www.tiktok.com/",
          "Origin": "https://www.tiktok.com",
      }
      r = http_session.get(url, headers=img_headers, timeout=6)
      if r.status_code == 200:
        im = Image.open(io.BytesIO(r.content))
        g = TikTokService._pil_flatten_gray(im)
        return image_to_2bpp(g, w, h, casio_polarity=casio_polarity)
    except Exception as e:
      log("IMG_ERR", f"Fetch image error: {e}")
    return None


class TikTokQRLogin:

  def __init__(self):
    self.session = requests.Session()
    self.token = ""
    self.qr_url = ""
    self.status = "idle"
    self.csrf_token = ""
    self.confirmed_username = ""
    self.base_origin = "https://www.tiktok.com"

  def request_new_qr(self) -> Optional[tuple[bytes, int, int]]:
    api_url = (
        "https://www.tiktok.com/passport/web/get_qrcode/"
        "?next=https%3A%2F%2Fwww.tiktok.com&aid=1459"
        "&sdk_version=2.1.5-tiktok&device_platform=web_pc"
    )
    qr_headers = {
        **DEFAULT_HEADERS,
        "Referer": "https://www.tiktok.com/login",
        "Origin": "https://www.tiktok.com",
    }
    log("QR_DBG", "1. Đang khởi tạo phiên cookie tại tiktok.com/login...")
    try:
      r_init = self.session.get(
          "https://www.tiktok.com/login", headers=DEFAULT_HEADERS, timeout=6
      )
      # Lưu lại domain thực tế sau khi TikTok redirect (nếu có)
      if r_init.url:
        from urllib.parse import urlparse

        parsed = urlparse(r_init.url)
        self.base_origin = f"{parsed.scheme}://{parsed.netloc}"

      cookies_dict = self.session.cookies.get_dict()
      csrf = (
          cookies_dict.get("passport_csrf_token")
          or cookies_dict.get("passport_csrf_token_default")
          or cookies_dict.get("tt_csrf_token")
          or ""
      )
      log(
          "QR_DBG",
          f"2. Cookies nhận được: {list(cookies_dict.keys())} | CSRF: {csrf[:10]}...",
      )

      if csrf:
        qr_headers["x-tt-passport-csrf-token"] = csrf
        self.csrf_token = csrf

      r = self.session.post(api_url, data={}, headers=qr_headers, timeout=8)
      log("QR_DBG", f"3. get_qrcode HTTP={r.status_code} | Body={r.text[:220]}")

      if r.status_code == 200:
        res = r.json()
        data = res.get("data", {})
        if data.get("token"):
          self.token = data["token"]
          self.qr_url = data.get(
              "qrcode_index_url",
              f"https://www.tiktok.com/login/qr?token={self.token}",
          )
          self.status = "waiting"
          self.confirmed_username = ""
          log("QR_DBG", f"4. Tạo QR thành công! Token={self.token[:18]}...")

          qr = qrcode.QRCode(
              box_size=1,
              border=2,
              error_correction=qrcode.constants.ERROR_CORRECT_L,
          )
          qr.add_data(self.qr_url)
          qr.make(fit=True)
          return qr_matrix_to_1bpp(qr.get_matrix(), box_size=2, max_size=56)
    except Exception as e:
      log("QR_ERR", f"Request QR Exception: {e}")

    return None

  def check_status(self) -> Dict[str, Any]:
    if not self.token:
      return {"status": "idle"}

    # Phải truyền đầy đủ tham số giống hệt lúc gọi get_qrcode
    check_url = f"{self.base_origin}/passport/web/check_qrconnect/"
    params = {
        "next": "https://www.tiktok.com",
        "token": self.token,
        "aid": "1459",
        "sdk_version": "2.1.5-tiktok",
        "device_platform": "web_pc",
    }
    headers = {
        **DEFAULT_HEADERS,
        "Referer": "https://www.tiktok.com/login",
        "Origin": self.base_origin,
    }
    if self.csrf_token:
      headers["x-tt-passport-csrf-token"] = self.csrf_token

    try:
      r = self.session.get(check_url, params=params, headers=headers, timeout=6)
      cookies_now = self.session.cookies.get_dict()

      # IN LOG DEBUG CHI TIẾT MỖI LẦN POLL ĐỂ BẠN THEO DÕI TRÊN RENDER
      log(
          "QR_POLL_DBG",
          f"HTTP={r.status_code} | Body={r.text[:250]} | Cookies={list(cookies_now.keys())}",
      )

      if r.status_code == 200:
        res_json = r.json()
        data = res_json.get("data", {})
        if not isinstance(data, dict):
          data = {}

        raw_st = str(data.get("status", "")).lower().strip()
        err_code = data.get("error_code", 0)
        redirect_url = data.get("redirect_url", "")

        # Kiểm tra xem TikTok đã cấp cookie đăng nhập (sessionid / sid_tt) chưa
        has_session_cookie = any(
            k in cookies_now
            for k in ["sessionid", "sessionid_ss", "sid_tt", "uid_tt"]
        )

        # Bắt mọi trường hợp TikTok báo ĐÃ QUÉT MÃ
        if raw_st in ["scanned", "scan", "2"]:
          self.status = "scanned"
          return {"status": "scanned", "data": data}

        # Bắt mọi trường hợp TikTok báo ĐÃ XÁC NHẬN THÀNH CÔNG
        if (
            raw_st in ["confirmed", "confirm", "success", "3"]
            or bool(redirect_url)
            or has_session_cookie
        ):
          self.status = "confirmed"
          log("QR_DBG", ">>> XÁC NHẬN ĐĂNG NHẬP QR THÀNH CÔNG! <<<")

          # Gọi tiếp redirect_url (nếu có) để hoàn tất gắn cookie phiên và lấy thông tin tài khoản
          if redirect_url:
            try:
              self.session.get(redirect_url, headers=headers, timeout=5)
            except Exception:
              pass

          self.confirmed_username = (
              data.get("screen_name")
              or data.get("unique_id")
              or data.get("username")
              or self._fetch_logged_in_username()
              or "tiktok"
          )
          return {"status": "confirmed", "data": data}

        if raw_st in ["expired", "expire", "4"] or err_code in [1031, 1032]:
          self.status = "expired"
          return {"status": "expired", "data": data}

    except Exception as e:
      log("QR_ERR", f"Check status exception: {e}")

    return {"status": self.status}

  def _fetch_logged_in_username(self) -> str:
    """Lấy username thật của tài khoản vừa đăng nhập từ cookie phiên."""
    try:
      r = self.session.get(
          "https://www.tiktok.com/passport/web/account/info/?aid=1459",
          headers=DEFAULT_HEADERS,
          timeout=5,
      )
      if r.status_code == 200:
        d = r.json().get("data", {})
        uname = d.get("username") or d.get("screen_name") or ""
        if uname:
          log("QR_DBG", f"Lấy được username từ session: @{uname}")
          return uname
    except Exception as e:
      log("QR_ERR", f"Fetch account info error: {e}")
    return ""


def _terminate_proc(proc: Optional[subprocess.Popen]):
  if not proc:
    return
  try:
    if proc.poll() is None:
      proc.terminate()
      try:
        proc.wait(timeout=0.4)
      except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=0.4)
  except Exception:
    pass


def _safe_remove(path: str):
  if path and os.path.exists(path):
    try:
      os.remove(path)
    except Exception:
      pass


def _probe_video_size(mp4_path: str) -> tuple[int, int]:
  """Đọc kích thước hiển thị (width, height) thật của file MP4 cục bộ (< 15ms)."""
  try:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
        "-of",
        "json",
        mp4_path,
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=4)
    info = json.loads(out.decode("utf-8", errors="ignore"))
    streams = info.get("streams", [])
    if streams:
      st = streams[0]
      w = int(st.get("width", 0) or 0)
      h = int(st.get("height", 0) or 0)
      rot = 0
      tags = st.get("tags") or {}
      if "rotate" in tags:
        try:
          rot = int(float(tags["rotate"]))
        except Exception:
          pass
      for sd in st.get("side_data_list") or []:
        if "rotation" in sd:
          try:
            rot = int(float(sd["rotation"]))
          except Exception:
            pass
      if abs(rot) % 180 == 90:
        w, h = h, w
      if w > 0 and h > 0:
        return w, h
  except Exception:
    pass
  return 576, 1024  # Mặc định tỉ lệ 9:16 của TikTok


def _download_and_prepare_sync(
    play_url: str, key: str
) -> Optional[Dict[str, Any]]:
  """Tải MP4 1 lần về /tmp -> đo tỉ lệ -> tách PCM 1 lần (< 40ms). Không mở 2 luồng CDN!"""
  safe_key = hashlib.md5(f"{key}:{time.time()}".encode("utf-8")).hexdigest()[:12]
  tmp_dir = tempfile.gettempdir()
  mp4_path = os.path.join(tmp_dir, f"febon_tt_{safe_key}.mp4")
  pcm_path = os.path.join(tmp_dir, f"febon_tt_{safe_key}.pcm")

  try:
    fake_agent = DEFAULT_HEADERS["User-Agent"]
    is_tiktok_url = any(
        k in play_url.lower() for k in ["tiktok", "byteoversea", "ibytedtos"]
    )
    dl_headers = {"User-Agent": fake_agent}
    if is_tiktok_url:
      dl_headers["Referer"] = "https://www.tiktok.com/"

    with http_session.get(
        play_url, headers=dl_headers, stream=True, timeout=(6, 20)
    ) as r:
      if r.status_code != 200:
        log("DL_ERR", f"HTTP {r.status_code} khi tải MP4 {key}")
        return None
      total = 0
      max_bytes = 25 * 1024 * 1024  # Giới hạn an toàn 25MB/video
      with open(mp4_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
          if not chunk:
            continue
          f.write(chunk)
          total += len(chunk)
          if total >= max_bytes:
            break

    if total < 4096:
      _safe_remove(mp4_path)
      return None

    src_w, src_h = _probe_video_size(mp4_path)
    # Video dọc (9:16) luôn encode sẵn transpose=1 (114x64 siêu nét), ESP32 tự lật 0ms!
    src_rot = 1 if src_h > src_w else 0
    if src_rot == 1:
      content_w = min(JPEG_W, max(16, int(round(JPEG_H * (src_h / src_w)))))
    else:
      content_w = min(JPEG_W, max(16, int(round(JPEG_H * (src_w / src_h)))))

    # Tách toàn bộ audio 1 lần từ file cục bộ ra .pcm (tốn ~20-50ms, giúp chỉ chạy 1 ffmpeg duy nhất khi phát!)
    pcm_cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        mp4_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        f"{AUDIO_SAMPLE_RATE}",
        "-f",
        "s16le",
        pcm_path,
    ]
    subprocess.run(
        pcm_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
    )
    if not os.path.exists(pcm_path) or os.path.getsize(pcm_path) == 0:
      _safe_remove(pcm_path)
      pcm_path = ""

    return {
        "mp4_path": mp4_path,
        "pcm_path": pcm_path,
        "src_w": src_w,
        "src_h": src_h,
        "src_rot": src_rot,
        "content_w": content_w,
    }
  except Exception as e:
    log("DL_ERR", f"Lỗi tải/chuẩn bị MP4 ({key}): {e}")
    _safe_remove(mp4_path)
    _safe_remove(pcm_path)
    return None


class LocalVideoMedia:
  """File MP4 + PCM đã tải sẵn trên đĩa tạm (/tmp) để phát 1 ffmpeg duy nhất, không bao giờ cắt cụt."""

  def __init__(self, key: str, play_url: str, cover_url: str):
    self.key = key
    self.play_url = play_url
    self.cover_url = cover_url
    self.mp4_path: str = ""
    self.pcm_path: str = ""
    self.src_rot: int = 1
    self.content_w: int = 114
    self.cover_jpeg: Optional[bytes] = None
    self.ready: bool = False
    self.failed: bool = False
    self.last_used: float = time.time()
    self.ready_event: asyncio.Event = asyncio.Event()
    self.prepare_task: Optional[asyncio.Task] = None

  def cleanup(self):
    if self.prepare_task and not self.prepare_task.done():
      self.prepare_task.cancel()
    self.ready_event.set()
    _safe_remove(self.mp4_path)
    _safe_remove(self.pcm_path)
    self.mp4_path = ""
    self.pcm_path = ""


class ClientSession:

  def __init__(self, send_packet_fn, client_id: str = "Client"):
    self._raw_send_packet = send_packet_fn
    self._send_lock = asyncio.Lock()
    self._cmd_lock = asyncio.Lock()
    self.client_id = client_id
    self.current_feed: List[Dict[str, Any]] = []
    self.current_video_idx: int = 0
    self.is_playing: bool = True
    self.use_jpeg: bool = False
    self.video_proc: Optional[subprocess.Popen] = None
    self.audio_proc: Optional[subprocess.Popen] = None
    self.stream_task: Optional[asyncio.Task] = None
    self.comments_task: Optional[asyncio.Task] = None
    self.cover_task: Optional[asyncio.Task] = None
    self.qr_poll_task: Optional[asyncio.Task] = None
    self._play_gen: int = 0
    self._media_cache: Dict[str, LocalVideoMedia] = {}
    self._active_media: Optional[LocalVideoMedia] = None
    self._stream_credits: int = INIT_BURST_CREDITS
    self._credit_event: asyncio.Event = asyncio.Event()
    self._credit_event.set()
    self.qr_service = TikTokQRLogin()
    self.is_active = True
    self.is_rotated: bool = False
    self.all_comments: List[Dict[str, Any]] = []
    self.comments_sent_idx: int = 0
    self._comments_loaded_vid: str = ""
    self._avatar_cache: Dict[str, bytes] = {}
    self._comment_media_map: Dict[tuple[str, str], str] = {}
    self.last_meta_line: str = ""

  def _make_media_key(self, video_info: Dict[str, Any]) -> str:
    return str(video_info.get("video_id") or video_info.get("id") or "")

  def _evict_cache_if_needed(self, keep_keys: Optional[set] = None):
    keep_keys = keep_keys or set()
    while len(self._media_cache) > MAX_CACHE_ENTRIES:
      candidates = [
          (k, m)
          for k, m in self._media_cache.items()
          if k not in keep_keys and m is not self._active_media
      ]
      if not candidates:
        break
      oldest_k, oldest_m = min(candidates, key=lambda kv: kv[1].last_used)
      oldest_m.cleanup()
      del self._media_cache[oldest_k]

  def _clear_all_cache(self):
    for m in list(self._media_cache.values()):
      m.cleanup()
    self._media_cache.clear()
    self._active_media = None

  def _get_or_prepare_media(
      self, video_info: Dict[str, Any]
  ) -> LocalVideoMedia:
    key = self._make_media_key(video_info)
    m = self._media_cache.get(key)
    if m and not m.failed:
      m.last_used = time.time()
      if not m.ready and (m.prepare_task is None or m.prepare_task.done()):
        m.prepare_task = asyncio.create_task(self._prepare_media_async(m))
      return m
    if m:
      m.cleanup()
    m = LocalVideoMedia(
        key=key,
        play_url=video_info.get("play", ""),
        cover_url=video_info.get("cover", ""),
    )
    self._media_cache[key] = m
    m.prepare_task = asyncio.create_task(self._prepare_media_async(m))
    self._evict_cache_if_needed({key})
    return m

  async def _prepare_media_async(self, media: LocalVideoMedia):
    try:
      if media.cover_url and media.cover_jpeg is None:
        asyncio.create_task(self._populate_media_cover(media))
      res = await asyncio.to_thread(
          _download_and_prepare_sync, media.play_url, media.key
      )
      if not self.is_active:
        if res:
          _safe_remove(res["mp4_path"])
          _safe_remove(res["pcm_path"])
        return
      if res:
        media.mp4_path = res["mp4_path"]
        media.pcm_path = res["pcm_path"]
        media.src_rot = res["src_rot"]
        media.content_w = res["content_w"]
        media.ready = True
      else:
        media.failed = True
    except asyncio.CancelledError:
      pass
    except Exception as e:
      log("DL_ERR", f"[{self.client_id}] Prepare media err: {e}")
      media.failed = True
    finally:
      media.ready_event.set()

  def _prefetch_next_mp4(self):
    """Chỉ tải ngầm file MP4 + tách PCM cho video #i+1 (0% tải ffmpeg video nền!)."""
    if not self.use_jpeg or not self.is_active or not self.current_feed:
      return
    next_idx = self.current_video_idx + 1
    if next_idx >= len(self.current_feed):
      return
    next_info = self.current_feed[next_idx]
    if not next_info.get("play"):
      return
    key = self._make_media_key(next_info)
    if key in self._media_cache and not self._media_cache[key].failed:
      return
    keep = {key}
    if self._active_media:
      keep.add(self._active_media.key)
    self._evict_cache_if_needed(keep)
    log(
        "PREFETCH",
        f"[{self.client_id}] Tải trước MP4 Video [{next_idx}]: {next_info.get('title', '')[:32]}",
    )
    self._get_or_prepare_media(next_info)

  async def _populate_media_cover(self, media: LocalVideoMedia):
    if not media.cover_url or media.cover_jpeg is not None:
      return
    cover = await asyncio.to_thread(
        TikTokService.fetch_cover_jpeg, media.cover_url, JPEG_W, JPEG_H, 45
    )
    if cover:
      media.cover_jpeg = cover

  async def send_packet(self, pkt_type: int, data: bytes):
    if not self.is_active:
      return
    async with self._send_lock:
      try:
        await self._raw_send_packet(pkt_type, data)
      except Exception as e:
        log("TX_ERR", f"[{self.client_id}] Send packet failed: {e}")
        self.is_active = False

  async def send_text(self, text: str):
    data = text.encode("utf-8")
    if not text.endswith("\n"):
      data += b"\n"
    await self.send_packet(PKT_TEXT, data)

  async def send_toast(self, msg: str):
    await self.send_text(f"TOAST|{msg}")

  async def stop_streaming_async(self):
    self._play_gen += 1
    self._active_media = None
    self._credit_event.set()

    for attr in ("comments_task", "cover_task", "stream_task"):
      t = getattr(self, attr, None)
      if t and not t.done():
        t.cancel()
        try:
          await t
        except (asyncio.CancelledError, Exception):
          pass
      setattr(self, attr, None)

    v_proc, a_proc = self.video_proc, self.audio_proc
    self.video_proc = None
    self.audio_proc = None
    if v_proc or a_proc:
      await asyncio.to_thread(_terminate_proc, v_proc)
      await asyncio.to_thread(_terminate_proc, a_proc)

  def stop_streaming(self):
    self._play_gen += 1
    self._active_media = None
    self._credit_event.set()
    for attr in ("comments_task", "cover_task", "stream_task"):
      t = getattr(self, attr, None)
      if t and not t.done():
        t.cancel()
      setattr(self, attr, None)
    _terminate_proc(self.video_proc)
    _terminate_proc(self.audio_proc)
    self.video_proc = None
    self.audio_proc = None

  async def play_current_video(self):
    await self.stop_streaming_async()
    self.is_playing = True
    if not self.current_feed or self.current_video_idx >= len(
        self.current_feed
    ):
      return

    video_info = self.current_feed[self.current_video_idx]
    play_url = video_info.get("play", "")
    if not play_url:
      return

    my_gen = self._play_gen
    self._comments_loaded_vid = ""
    self.all_comments = []
    self._comment_media_map.clear()

    self._stream_credits = INIT_BURST_CREDITS
    self._credit_event.set()

    if self.use_jpeg:
      media = self._get_or_prepare_media(video_info)
      self._active_media = media
      if not media.ready:
        self.cover_task = asyncio.create_task(
            self._send_cover_preview(media, my_gen)
        )
      self.stream_task = asyncio.create_task(
          self._stream_local_media(media, video_info, my_gen)
      )
    else:
      title = clean_utf8_bmp(video_info.get("title", "TikTok Video"))[:60]
      author = clean_utf8_bmp(
          video_info.get("author", {}).get("unique_id", "tiktok")
      )[:24]
      likes = format_compact_count(video_info.get("digg_count", 0))
      cmts = format_compact_count(video_info.get("comment_count", 0))
      music = clean_utf8_bmp(
          video_info.get("music_info", {}).get("title", "Âm thanh gốc")
      )[:40]
      dur = int(video_info.get("duration", 0))
      meta_line = f"META|{title}|@{author.lstrip('@')}|{likes}|{cmts}|{music}|0|{dur}"
      self.last_meta_line = meta_line
      await self.send_text(meta_line)
      self.stream_task = asyncio.create_task(
          self._stream_legacy_2bpp(play_url, my_gen)
      )

  async def _send_cover_preview(self, media: LocalVideoMedia, my_gen: int):
    try:
      if media.cover_jpeg is None and media.cover_url:
        await self._populate_media_cover(media)
      if (
          media.cover_jpeg
          and self.is_active
          and self._play_gen == my_gen
          and self.is_playing
      ):
        await self.send_packet(PKT_COVER_JPEG, media.cover_jpeg)
    except asyncio.CancelledError:
      pass

  async def _wait_credit(self, my_gen: int) -> bool:
    while (
        self._stream_credits <= 0
        and self.is_active
        and self.is_playing
        and self._play_gen == my_gen
    ):
      self._credit_event.clear()
      try:
        await asyncio.wait_for(self._credit_event.wait(), timeout=1.0)
      except asyncio.TimeoutError:
        pass
    return self.is_active and self.is_playing and self._play_gen == my_gen

  async def _stream_local_media(
      self, media: LocalVideoMedia, video_info: Dict[str, Any], my_gen: int
  ):
    """Phát từ file MP4/PCM cục bộ bằng DUY NHẤT 1 tiến trình ffmpeg ở 15 FPS -> mượt, trọn vẹn, không bao giờ cắt cụt."""
    video_proc = None
    pcm_file = None
    try:
      if not media.ready and not media.failed:
        await media.ready_event.wait()

      if not self.is_active or not self.is_playing or self._play_gen != my_gen:
        return

      if media.failed or not media.mp4_path or not os.path.exists(media.mp4_path):
        await self.send_toast("Không tải được video")
        self.is_playing = False
        return

      title = clean_utf8_bmp(video_info.get("title", "TikTok Video"))[:60]
      author = clean_utf8_bmp(
          video_info.get("author", {}).get("unique_id", "tiktok")
      )[:24]
      likes = format_compact_count(video_info.get("digg_count", 0))
      cmts = format_compact_count(video_info.get("comment_count", 0))
      music = clean_utf8_bmp(
          video_info.get("music_info", {}).get("title", "Âm thanh gốc")
      )[:40]
      dur = int(video_info.get("duration", 0))

      # META mở rộng: ...|isLiked|dur|fps|srcRot|contentW (tương thích ngược hoàn toàn)
      meta_line = (
          f"META|{title}|@{author.lstrip('@')}|{likes}|{cmts}|{music}|0|"
          f"{dur}|{JPEG_FPS}|{media.src_rot}|{media.content_w}"
      )
      self.last_meta_line = meta_line
      log(
          "STREAM",
          f"[{self.client_id}] Phát Video [{self.current_video_idx}] (15FPS srcRot={media.src_rot} w={media.content_w}): {title}",
      )
      await self.send_text(meta_line)

      loop = asyncio.get_event_loop()
      raw_frame_size = JPEG_W * JPEG_H
      prefetch_triggered = False

      vf_prefix = "transpose=1," if media.src_rot == 1 else ""
      vf_filter = (
          f"{vf_prefix}scale={JPEG_W}:{JPEG_H}:"
          "force_original_aspect_ratio=decrease:flags=fast_bilinear,"
          f"pad={JPEG_W}:{JPEG_H}:(ow-iw)/2:(oh-ih)/2,format=gray"
      )
      video_cmd = [
          "ffmpeg",
          "-loglevel",
          "error",
          "-threads",
          "1",
          "-i",
          media.mp4_path,
          "-vf",
          vf_filter,
          "-f",
          "rawvideo",
          "-pix_fmt",
          "gray",
          "-r",
          f"{JPEG_FPS}",
          "-an",
          "-",
      ]

      while self.is_active and self.is_playing and self._play_gen == my_gen:
        video_proc = subprocess.Popen(
            video_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self.video_proc = video_proc
        pcm_file = (
            open(media.pcm_path, "rb")
            if media.pcm_path and os.path.exists(media.pcm_path)
            else None
        )

        frame_idx = 0
        while self.is_active and self.is_playing and self._play_gen == my_gen:
          if not await self._wait_credit(my_gen):
            return

          raw_gray = await loop.run_in_executor(
              None, read_stream_exact, video_proc.stdout, raw_frame_size
          )
          if not raw_gray or len(raw_gray) < raw_frame_size:
            break
          if not self.is_active or not self.is_playing or self._play_gen != my_gen:
            return

          jpeg_bytes = await loop.run_in_executor(
              None, image_to_gray_jpeg, raw_gray, JPEG_W, JPEG_H, JPEG_QUALITY
          )
          target_audio_samples = int(
              (frame_idx + 1) * AUDIO_SAMPLE_RATE / JPEG_FPS
          ) - int(frame_idx * AUDIO_SAMPLE_RATE / JPEG_FPS)
          target_audio_bytes = target_audio_samples * 2
          pcm_bytes = b""
          if pcm_file:
            pcm_bytes = pcm_file.read(target_audio_bytes)
            if len(pcm_bytes) % 2 != 0:
              pcm_bytes = pcm_bytes[:-1]

          frame_idx += 1
          self._stream_credits -= 1

          await self.send_packet(PKT_VIDEO_JPEG, jpeg_bytes)
          if pcm_bytes:
            await self.send_packet(PKT_AUDIO, pcm_bytes)

          if not prefetch_triggered and frame_idx >= 24:
            prefetch_triggered = True
            self._prefetch_next_mp4()

          if (frame_idx & 3) == 0:
            await asyncio.sleep(0)

        if pcm_file:
          pcm_file.close()
          pcm_file = None
        await asyncio.to_thread(_terminate_proc, video_proc)
        if self.video_proc is video_proc:
          self.video_proc = None
        video_proc = None

        if frame_idx == 0:
          await self.send_toast("Không giải mã được video")
          self.is_playing = False
          return

        # Phát hết 100% file cục bộ -> lặp mượt từ đầu (không reset buffer!)
        await asyncio.sleep(0.05)
    except asyncio.CancelledError:
      pass
    except Exception as e:
      log("STREAM_ERR", f"[{self.client_id}] Local stream error: {e}")
    finally:
      if pcm_file:
        try:
          pcm_file.close()
        except Exception:
          pass
      await asyncio.to_thread(_terminate_proc, video_proc)
      if self.video_proc is video_proc:
        self.video_proc = None

  async def _get_cached_avatar_16(
      self, avt_url: str, gray8: bool
  ) -> Optional[bytes]:
    if not avt_url:
      return None
    cache_key = f"{'g8' if gray8 else '2b'}:{avt_url}"
    if cache_key in self._avatar_cache:
      return self._avatar_cache[cache_key]
    if gray8:
      data = await asyncio.to_thread(
          TikTokService.fetch_image_gray8, avt_url, 16, 16
      )
      need = 256
    else:
      data = await asyncio.to_thread(
          TikTokService.fetch_image_bitmap, avt_url, 16, 16, True
      )
      need = 64
    if data and len(data) >= need:
      if len(self._avatar_cache) >= 64:
        self._avatar_cache.pop(next(iter(self._avatar_cache)))
      self._avatar_cache[cache_key] = data[:need]
      return data[:need]
    return None

  async def _build_and_send_comment(self, c: Dict[str, Any]):
    user_obj = c.get("user", {}) if isinstance(c.get("user"), dict) else {}
    c_author = clean_utf8_bmp(
        user_obj.get("unique_id") or user_obj.get("nickname") or "user"
    )
    c_text = clean_utf8_bmp(c.get("text", ""))
    c_likes = format_compact_count(c.get("digg_count", 0))

    # Avatar thật: gửi 8-bit grayscale (256 B) để ESP32 tự dither R2 động (firmware cũ giữ 2bpp 64 B)
    use_gray8 = self.use_jpeg
    avt_url = (
        TikTokService._extract_url(user_obj.get("avatar"))
        or TikTokService._extract_url(user_obj.get("avatar_thumb"))
        or TikTokService._extract_url(user_obj.get("avatar_medium"))
        or TikTokService._extract_url(user_obj.get("avatar_larger"))
    )
    avt_bytes = (
        await self._get_cached_avatar_16(avt_url, gray8=use_gray8)
        if avt_url
        else None
    )
    has_avt = 1 if avt_bytes else 0

    # Ảnh / nhãn dán bình luận (tĩnh hoặc động GIF/WebP -> 8-bit grayscale raw, ESP32 tự dither R2 động)
    media_url = (
        TikTokService._extract_url(c.get("sticker"))
        or TikTokService._extract_url(c.get("sticker_list"))
        or TikTokService._extract_url(c.get("image_list"))
    )
    sticker_payload = b""
    has_sticker = 0
    is_anim = 0
    n_frames = 1
    interval = 100
    sw = 0
    sh = 0
    fmt = 1 if use_gray8 else 0
    if media_url:
      self._comment_media_map[(c_author, c_text)] = media_url
      res = await asyncio.to_thread(
          TikTokService.fetch_comment_media_gray8, media_url, 32, 32, 6
      )
      if res:
        raw_g, sw, sh, anim_flag, n_frames, interval = res
        header_est = 160 + (len(avt_bytes) if avt_bytes else 0)
        if header_est + len(raw_g) <= 16200:
          sticker_payload = raw_g
          has_sticker = 1
          is_anim = 1 if anim_flag else 0
          fmt = 1

    cmt_line = (
        f"CMT|{c_author}|{c_text}|{c_likes}|0|0|vừa xong|{has_avt}|{has_sticker}|{is_anim}|{n_frames}|{interval}|{sw}|{sh}|{fmt}\n"
        .encode("utf-8")
    )
    payload = cmt_line
    if has_avt and avt_bytes:
      payload += avt_bytes
    if has_sticker and sticker_payload:
      payload += sticker_payload
    await self.send_packet(PKT_TEXT, payload)

  async def _load_comments_background(
      self, video_info, author, play_url, my_gen: int
  ):
    try:
      vid = video_info.get("video_id", video_info.get("id", ""))
      web_post_url = (
          f"https://www.tiktok.com/@{author.lstrip('@')}/video/{vid}"
          if vid
          else play_url
      )
      comments = await asyncio.to_thread(
          TikTokService.fetch_comments, web_post_url, 25
      )
      if not self.is_active or self._play_gen != my_gen:
        return
      self.all_comments = comments
      self._comment_media_map.clear()
      self.comments_sent_idx = min(12, len(comments))
      await self.send_text("CMD:CLEAR")
      for c in comments[: self.comments_sent_idx]:
        if not self.is_active or self._play_gen != my_gen:
          break
        await self._build_and_send_comment(c)
    except asyncio.CancelledError:
      pass

  async def _stream_legacy_2bpp(self, play_url: str, my_gen: int):
    """Fallback tương thích ngược 100% cho firmware cũ chưa bật chế độ GrayJPEG."""
    video_proc = None
    audio_proc = None
    try:
      fake_agent = DEFAULT_HEADERS["User-Agent"]
      is_tiktok_url = any(
          k in play_url.lower() for k in ["tiktok", "byteoversea", "ibytedtos"]
      )
      headers_str = (
          f"Referer: https://www.tiktok.com/\r\nUser-Agent: {fake_agent}\r\n"
          if is_tiktok_url
          else f"User-Agent: {fake_agent}\r\n"
      )
      net_opts = [
          "-loglevel",
          "error",
          "-headers",
          headers_str,
          "-reconnect",
          "1",
          "-reconnect_streamed",
          "1",
          "-reconnect_delay_max",
          "5",
          "-rw_timeout",
          "15000000",
          "-user_agent",
          fake_agent,
      ]
      vf_prefix = "transpose=1," if self.is_rotated else ""
      vf_filter = (
          f"{vf_prefix}scale={FRAME_W}:{FRAME_H}:"
          "force_original_aspect_ratio=decrease:flags=fast_bilinear,"
          f"pad={FRAME_W}:{FRAME_H}:(ow-iw)/2:(oh-ih)/2,format=gray"
      )
      video_cmd = [
          "ffmpeg",
          "-threads",
          "1",
          *net_opts,
          "-i",
          play_url,
          "-vf",
          vf_filter,
          "-f",
          "rawvideo",
          "-pix_fmt",
          "gray",
          "-r",
          "12",
          "-an",
          "-",
      ]
      audio_cmd = [
          "ffmpeg",
          "-threads",
          "1",
          *net_opts,
          "-i",
          play_url,
          "-vn",
          "-acodec",
          "pcm_s16le",
          "-ac",
          "1",
          "-ar",
          f"{AUDIO_SAMPLE_RATE}",
          "-f",
          "s16le",
          "-",
      ]

      video_proc = subprocess.Popen(
          video_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
      )
      audio_proc = subprocess.Popen(
          audio_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
      )
      self.video_proc = video_proc
      self.audio_proc = audio_proc

      loop = asyncio.get_event_loop()
      raw_frame_size = FRAME_W * FRAME_H
      frame_idx = 0
      start_stream_time = time.time()

      while self.is_active and self.is_playing and self._play_gen == my_gen:
        raw_gray = await loop.run_in_executor(
            None, read_stream_exact, video_proc.stdout, raw_frame_size
        )
        if not raw_gray or len(raw_gray) < raw_frame_size:
          break
        if self._play_gen != my_gen or not self.is_active or not self.is_playing:
          break

        img = Image.frombytes("L", (FRAME_W, FRAME_H), raw_gray)
        frame_2bpp = image_to_2bpp(img, FRAME_W, FRAME_H)
        await self.send_packet(PKT_VIDEO, frame_2bpp)

        target_audio_samples = int(
            (frame_idx + 1) * AUDIO_SAMPLE_RATE / 12
        ) - int(frame_idx * AUDIO_SAMPLE_RATE / 12)
        target_audio_bytes = target_audio_samples * 2
        frame_idx += 1

        audio_chunk = await loop.run_in_executor(
            None, read_stream_exact, audio_proc.stdout, target_audio_bytes
        )
        if len(audio_chunk) % 2 != 0:
          audio_chunk = audio_chunk[:-1]
        if audio_chunk:
          await self.send_packet(PKT_AUDIO, audio_chunk)

        if frame_idx <= 12:
          await asyncio.sleep(0.005)
          start_stream_time = time.time() - 1.0
        else:
          expected_time = start_stream_time + (frame_idx / 12.0)
          await asyncio.sleep(max(0.002, expected_time - time.time()))

      if self.is_active and self.is_playing and self._play_gen == my_gen:
        if frame_idx == 0:
          await self.send_toast("Đang chuyển nguồn phát...")
          self.is_playing = False
        else:
          if self.last_meta_line:
            await self.send_text(self.last_meta_line)
          await asyncio.sleep(0.25)
          if self.is_active and self.is_playing and self._play_gen == my_gen:
            self.stream_task = asyncio.create_task(
                self._stream_legacy_2bpp(play_url, my_gen)
            )
    except asyncio.CancelledError:
      pass
    except Exception as e:
      log("STREAM_ERR", f"[{self.client_id}] Legacy pipeline error: {e}")
    finally:
      await asyncio.to_thread(_terminate_proc, video_proc)
      await asyncio.to_thread(_terminate_proc, audio_proc)
      if self.video_proc is video_proc:
        self.video_proc = None
      if self.audio_proc is audio_proc:
        self.audio_proc = None

  async def handle_command(self, cmd_line: str):
    cmd_line = cmd_line.strip()
    if not cmd_line or cmd_line == "CMD:PING":
      return

    # Fast-path không khóa _cmd_lock cho ACK credit và đổi mode
    if cmd_line.startswith("CMD:ACK|"):
      try:
        add = int(cmd_line.split("|", 1)[1])
        if 0 < add <= 36:
          self._stream_credits = min(
              MAX_WINDOW_CREDITS, self._stream_credits + add
          )
          self._credit_event.set()
      except ValueError:
        pass
      return

    log("CMD", f"[{self.client_id}] Nhận lệnh: '{cmd_line}'")

    if cmd_line == "CMD:MODE|JPEG":
      self.use_jpeg = True
      return
    if cmd_line == "CMD:MODE|2BPP":
      self.use_jpeg = False
      return

    async with self._cmd_lock:
      if not self.is_active:
        return

      if cmd_line.startswith("CMD:READY") or cmd_line in (
          "CMD:FEED",
          "CMD:FOLLOWING",
      ):
        if "|JPEG" in cmd_line:
          self.use_jpeg = True
        await self.send_toast(
            "Đang tải Đang Follow..."
            if cmd_line == "CMD:FOLLOWING"
            else "Đang tải Đề xuất..."
        )
        self.is_playing = True
        self._clear_all_cache()
        self.current_feed = await asyncio.to_thread(TikTokService.fetch_feed, 12)
        self.current_video_idx = 0
        await self.play_current_video()

      elif cmd_line == "CMD:NEXT_VIDEO":
        self.is_playing = True
        if self.current_video_idx + 1 < len(self.current_feed):
          self.current_video_idx += 1
        else:
          new_items = await asyncio.to_thread(TikTokService.fetch_feed, 10)
          if new_items:
            self.current_feed.extend(new_items)
            self.current_video_idx += 1
          else:
            self.current_video_idx = 0
        await self.play_current_video()

      elif cmd_line == "CMD:PREV_VIDEO":
        self.is_playing = True
        if self.current_video_idx > 0:
          self.current_video_idx -= 1
        else:
          self.current_video_idx = max(0, len(self.current_feed) - 1)
        await self.play_current_video()

      elif cmd_line == "CMD:TOGGLE_PLAY":
        # Firmware mới tự Pause/Resume cục bộ 0ms không reset; chỉ giữ cho firmware legacy 2bpp
        if not self.use_jpeg:
          self.is_playing = not self.is_playing
          if self.is_playing and (
              not self.stream_task or self.stream_task.done()
          ):
            await self.play_current_video()
          elif not self.is_playing:
            await self.stop_streaming_async()

      elif cmd_line == "CMD:OPEN_CMT":
        # Chỉ tải bình luận theo yêu cầu khi người dùng mở mục bình luận (tránh chen luồng video!)
        if self.current_feed and self.current_video_idx < len(self.current_feed):
          video_info = self.current_feed[self.current_video_idx]
          vid = self._make_media_key(video_info)
          if vid != self._comments_loaded_vid:
            self._comments_loaded_vid = vid
            author = clean_utf8_bmp(
                video_info.get("author", {}).get("unique_id", "tiktok")
            )[:24]
            play_url = video_info.get("play", "")
            my_gen = self._play_gen
            if self.comments_task and not self.comments_task.done():
              self.comments_task.cancel()
            self.comments_task = asyncio.create_task(
                self._load_comments_background(video_info, author, play_url, my_gen)
            )

      elif cmd_line == "CMD:LIKE_VIDEO":
        await self.send_toast("Đã thả tim video ♥")

      elif cmd_line.startswith("CMD:SEARCH|"):
        query = cmd_line.split("|", 1)[1].strip()
        await self.stop_streaming_async()
        await self.send_text("CMD:LOADING|1")
        await self.send_toast(f"Đang tìm: {query[:16]}...")
        results = await asyncio.to_thread(
            TikTokService.search_videos, query, 12
        )
        await self.send_text("CMD:LOADING|0")
        if results:
          self._clear_all_cache()
          self.current_feed = results
          self.current_video_idx = 0
          await self.send_toast(f"Tìm thấy {len(results)} video!")
          await self.play_current_video()
        else:
          await self.send_toast("Không tìm thấy video")

      elif cmd_line.startswith("CMD:PROFILE|"):
        parts = cmd_line.split("|")
        username = (
            parts[1].strip() if len(parts) > 1 and parts[1].strip() else ""
        )
        if not username and self.current_feed:
          cur = self.current_feed[
              min(self.current_video_idx, len(self.current_feed) - 1)
          ]
          username = cur.get("author", {}).get("unique_id", "tiktok")
        await self.handle_profile_request(username or "tiktok")

      elif cmd_line.startswith("CMD:PLAY_GRID|"):
        video_id = cmd_line.split("|", 1)[1].strip()
        for idx, item in enumerate(self.current_feed):
          if str(item.get("id", "")) == video_id:
            self.current_video_idx = idx
            await self.play_current_video()
            break

      elif cmd_line == "CMD:PAUSE":
        self.is_playing = False
        await self.stop_streaming_async()

      elif cmd_line == "CMD:RESUME":
        self.is_playing = True
        if not self.stream_task or self.stream_task.done():
          await self.play_current_video()

      elif cmd_line.startswith("CMD:ROTATE|") or cmd_line == "CMD:TOGGLE_ROTATE":
        # Firmware mới xoay 100% cục bộ 0ms trên ESP32 không reload video!
        if not self.use_jpeg:
          self.is_rotated = (
              cmd_line.split("|", 1)[1].strip() == "1"
              if cmd_line.startswith("CMD:ROTATE|")
              else (not self.is_rotated)
          )
          if self.is_playing:
            await self.play_current_video()

      elif cmd_line.startswith("CMD:GET_FULL_IMG|"):
        parts = cmd_line.split("|", 2)
        c_author = parts[1].strip() if len(parts) > 1 else ""
        c_text = parts[2].strip() if len(parts) > 2 else ""
        media_url = self._comment_media_map.get((c_author, c_text), "")
        if media_url:
          await self.send_text("CMD:LOADING|1")
          res = await asyncio.to_thread(
              TikTokService.fetch_full_media_gray_jpeg, media_url, 96, 64, 8
          )
          await self.send_text("CMD:LOADING|0")
          if res:
            packed_jpegs, fw, fh, anim_flag, n_frames, interval = res
            hdr = (
                f"IMG_FULL|1|{1 if anim_flag else 0}|{n_frames}|{interval}|{fw}|{fh}|2\n"
                .encode("utf-8")
            )
            await self.send_packet(PKT_TEXT, hdr + packed_jpegs)
            return
        await self.send_text("IMG_FULL|0|0|1|100|0|0|0")
        await self.send_toast("Không có ảnh đầy đủ")

      elif cmd_line.startswith("CMD:COMMENT_VIDEO|"):
        text = clean_utf8_bmp(cmd_line.split("|", 1)[1])
        await self.send_toast("Đã đăng bình luận!")
        cmt_line = f"CMT|Bạn|{text}|1|0|0|vừa xong|0|0|0|1|100|0|0|0\n".encode(
            "utf-8"
        )
        await self.send_packet(PKT_TEXT, cmt_line)

      elif cmd_line.startswith("CMD:REPLY|"):
        parts = cmd_line.split("|")
        author = parts[1] if len(parts) > 1 else "user"
        reply_text = (
            parts[3]
            if len(parts) > 3
            else (parts[2] if len(parts) > 2 else "")
        )
        clean_reply = clean_utf8_bmp(f"@{author} {reply_text}")
        await self.send_toast("Đã gửi phản hồi!")
        cmt_line = (
            f"CMT|Bạn|{clean_reply}|1|0|1|vừa xong|0|0|0|1|100|0|0|0\n".encode(
                "utf-8"
            )
        )
        await self.send_packet(PKT_TEXT, cmt_line)

      elif cmd_line == "CMD:CMT:LOAD_MORE" or cmd_line.startswith(
          "CMD:VIEW_MORE|"
      ):
        await self.handle_load_more_comments()

      elif cmd_line == "CMD:LOGIN_QR" or cmd_line == "CMD:LOGIN_REFRESH":
        await self.handle_login_qr()

      elif cmd_line == "CMD:LOGIN_CONFIRM":
        self.qr_service.status = "confirmed"
        await self.send_text("QR_STATUS|confirmed|Đăng nhập thành công!")
        await self.send_toast("Đăng nhập thành công!")
        u = (
            self.qr_service.confirmed_username
            if self.qr_service.confirmed_username
            else "tiktok"
        )
        await self.handle_profile_request(u)

  async def handle_load_more_comments(self):
    if not self.all_comments or self.comments_sent_idx >= len(
        self.all_comments
    ):
      await self.send_text("CMD:DONE_VIEW_MORE")
      await self.send_toast("Đã hiển thị hết bình luận")
      return
    next_batch = self.all_comments[
        self.comments_sent_idx : self.comments_sent_idx + 10
    ]
    self.comments_sent_idx += len(next_batch)
    for c in next_batch:
      await self._build_and_send_comment(c)
    await self.send_text("CMD:DONE_VIEW_MORE")

  async def handle_login_qr(self):
    await self.stop_streaming_async()
    if self.qr_poll_task and not self.qr_poll_task.done():
      self.qr_poll_task.cancel()

    await self.send_text("CMD:LOADING|1")
    res = await asyncio.to_thread(self.qr_service.request_new_qr)
    await self.send_text("CMD:LOADING|0")
    if res:
      qr_bytes, w, h = res
      header = f"QR|waiting|{w}|{h}\n".encode("utf-8")
      await self.send_packet(PKT_TEXT, header + qr_bytes)
      await self.send_text("QR_STATUS|waiting|Mở TikTok > Quét mã QR")
      self.qr_poll_task = asyncio.create_task(self._poll_qr_status())
    else:
      await self.send_toast("Lỗi tạo mã QR")

  async def _poll_qr_status(self):
      last_sent_st = ""
      try:
        for tick in range(45):  # Tăng thời gian theo dõi lên 90 giây
          await asyncio.sleep(2.0)
          if not self.is_active or self.qr_service.status not in [
              "waiting",
              "scanned",
          ]:
            break
          res = await asyncio.to_thread(self.qr_service.check_status)
          st = res.get("status", "")

          if st == "scanned" and last_sent_st != "scanned":
            last_sent_st = "scanned"
            await self.send_text(
                "QR_STATUS|scanned|Đã quét! Bấm Xác nhận trên ĐT"
            )
            await self.send_toast("Điện thoại đã quét mã!")
          elif st == "confirmed":
            await self.send_text("QR_STATUS|confirmed|Đăng nhập thành công!")
            await self.send_toast("Đăng nhập thành công!")
            u = self.qr_service.confirmed_username or "tiktok"
            await self.handle_profile_request(u)
            break
          elif st == "expired":
            await self.send_text(
                "QR_STATUS|expired|Hết hạn! Bấm VAR để đổi mã"
            )
            break
          elif st == "waiting" and tick % 3 == 0:
            # Cập nhật nhịp đếm trên màn hình Casio để bạn biết Server vẫn đang poll sống
            await self.send_text(
                f"QR_STATUS|waiting|Đang chờ quét... (poll #{tick+1})"
            )
      except asyncio.CancelledError:
        pass

  async def handle_profile_request(self, username: str):
    await self.stop_streaming_async()
    await self.send_text("CMD:LOADING|1")

    info = await asyncio.to_thread(TikTokService.fetch_user_info, username)
    if not info:
      await self.send_toast("Không tải được hồ sơ")
      await self.send_text("CMD:LOADING|0")
      return

    unique_id = clean_utf8_bmp(info.get("unique_id", username))[:28]
    nickname = clean_utf8_bmp(info.get("nickname", username))[:28]
    followers = format_compact_count(info.get("follower_count", 0))
    following = format_compact_count(info.get("following_count", 0))
    likes = format_compact_count(info.get("heart_count", 0))
    bio = clean_utf8_bmp(info.get("signature", "TikTok Creator"))[:80]
    video_count = str(info.get("video_count", 0))

    avt_url = info.get("avatar_medium", "")
    use_gray8 = self.use_jpeg
    if use_gray8:
      avt_bytes = (
          await asyncio.to_thread(
              TikTokService.fetch_image_gray8, avt_url, 24, 24
          )
          if avt_url
          else None
      )
      avt_need = 576
    else:
      avt_bytes = (
          await asyncio.to_thread(
              TikTokService.fetch_image_bitmap, avt_url, 24, 24, True
          )
          if avt_url
          else None
      )
      avt_need = 144
    has_avt = 1 if avt_bytes and len(avt_bytes) >= avt_need else 0

    prof_fmt = 1 if use_gray8 else 0
    header_line = (
        f"PROF|@{unique_id.lstrip('@')}|{nickname}|{followers}|"
        f"{following}|{likes}|{bio}|0|{has_avt}|{video_count}|{prof_fmt}\n"
    )
    payload = header_line.encode("utf-8")
    if has_avt and avt_bytes:
      payload += avt_bytes[:avt_need]
    await self.send_packet(PKT_TEXT, payload)

    posts = await asyncio.to_thread(TikTokService.fetch_user_posts, username, 9)
    self.current_feed = posts

    for idx, post in enumerate(posts):
      if not self.is_active:
        break
      p_id = str(post.get("id", idx))
      p_plays = format_compact_count(
          post.get("play_count") or post.get("digg_count") or 1200
      )
      thumb_url = post.get("cover", "")
      if use_gray8:
        thumb_bytes = (
            await asyncio.to_thread(
                TikTokService.fetch_image_gray8, thumb_url, 54, 34
            )
            if thumb_url
            else None
        )
        t_need = 54 * 34
        if thumb_bytes and len(thumb_bytes) >= t_need:
          grid_line = f"GRID|{idx}|{p_id}|{p_plays}|54|34|1\n".encode("utf-8")
          await self.send_packet(PKT_TEXT, grid_line + thumb_bytes[:t_need])
      else:
        thumb_bytes = (
            await asyncio.to_thread(
                TikTokService.fetch_image_bitmap, thumb_url, 54, 34, True
            )
            if thumb_url
            else None
        )
        if thumb_bytes and len(thumb_bytes) >= 476:
          grid_line = f"GRID|{idx}|{p_id}|{p_plays}|54|34|0\n".encode("utf-8")
          await self.send_packet(PKT_TEXT, grid_line + thumb_bytes[:476])

    await self.send_text("CMD:LOADING|0")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
  client_ip = websocket.client.host if websocket.client else "unknown"
  client_port = websocket.client.port if websocket.client else 0
  cid = f"{client_ip}:{client_port}"

  await websocket.accept()
  log("WS_CONN", f"WebSocket Accepted for {cid}")

  async def raw_send_packet(pkt_type: int, data: bytes):
    length = len(data)
    header = bytes([MAGIC_BYTE, pkt_type, (length >> 8) & 0xFF, length & 0xFF])
    await websocket.send_bytes(header + data)

  session = ClientSession(raw_send_packet, client_id=f"WS-{cid}")

  try:
    while True:
      message = await websocket.receive()
      if "text" in message and message["text"]:
        asyncio.create_task(session.handle_command(message["text"]))
      elif "bytes" in message and message["bytes"]:
        raw = message["bytes"]
        if len(raw) >= 4 and raw[0] == MAGIC_BYTE and raw[1] == PKT_TEXT:
          cmd_str = raw[4:].decode("utf-8", errors="ignore")
          asyncio.create_task(session.handle_command(cmd_str))
  except WebSocketDisconnect:
    log("WS_DISC", f"[{cid}] Client disconnected")
  except Exception as e:
    log("WS_ERR", f"[{cid}] WebSocket error: {e}")
  finally:
    session.is_active = False
    if session.qr_poll_task and not session.qr_poll_task.done():
      session.qr_poll_task.cancel()
    await session.stop_streaming_async()
    session._clear_all_cache()


@app.get("/")
def index():
  return HTMLResponse("<h1>FebonOS TikTok Cloud Streamer [READY]</h1>")


if __name__ == "__main__":
  port = int(os.environ.get("PORT", 7860))
  uvicorn.run(app, host="0.0.0.0", port=port)