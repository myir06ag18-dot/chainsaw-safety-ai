from datetime import datetime, timedelta, timezone
import os
import re
import shutil
import subprocess
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO
import yt_dlp

st.set_page_config(
    page_title="ForestSafe | 農林作業安全フォーム診断", layout="wide"
)


def normalize_youtube_url(raw_url: str) -> str:
  url = raw_url.strip()
  patterns = [
      r"(?:v=|\/v\/|embed\/|youtu\.be\/|\/shorts\/)([a-zA-Z0-9_-]{11})"
  ]
  for pattern in patterns:
    match = re.search(pattern, url)
    if match:
      return f"https://www.youtube.com/watch?v={match.group(1)}"
  return url


def fetch_youtube_video(url: str):
  clean_url = normalize_youtube_url(url)
  if st.session_state.get("yt_cached_url") == clean_url and st.session_state.get(
      "yt_cached_path"
  ):
    if os.path.exists(st.session_state["yt_cached_path"]):
      return st.session_state["yt_cached_path"], clean_url, None

  temp_dir = tempfile.mkdtemp()
  output_template = os.path.join(temp_dir, "youtube_video.%(ext)s")

  configs = [
      {"client": ["tv"], "fmt": "best[height<=720]/best"},
      {
          "client": ["ios"],
          "fmt": "bestvideo[height<=720]/best[height<=720]/best",
      },
      {"client": ["android_vr"], "fmt": "bestvideo[height<=720]/best"},
  ]

  last_error = ""
  for cfg in configs:
    ydl_opts = {
        "format": cfg["fmt"],
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "geo_bypass": True,
        "nocheckcertificate": True,
        "socket_timeout": 20,
        "extractor_args": {"youtube": {"player_client": cfg["client"]}},
    }
    try:
      with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=True)
        downloaded_path = ydl.prepare_filename(info)
      if (
          os.path.exists(downloaded_path)
          and os.path.getsize(downloaded_path) > 0
      ):
        st.session_state["yt_cached_url"] = clean_url
        st.session_state["yt_cached_path"] = downloaded_path
        return downloaded_path, clean_url, None
    except Exception as e:
      last_error = str(e)
      continue

  return None, clean_url, last_error


def convert_to_playable_video(raw_path: str, base_name: str, out_fps: float):
  """Chromebook・スマホで再生可能な形式（H.264 MP4 または WebM）に変換してバイト列を返す"""
  ffmpeg_bin = shutil.which("ffmpeg")
  if not ffmpeg_bin:
    try:
      import imageio_ffmpeg

      ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
      ffmpeg_bin = None

  if ffmpeg_bin:
    h264_tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    h264_path = h264_tfile.name
    h264_tfile.close()
    try:
      subprocess.run(
          [
              ffmpeg_bin,
              "-y",
              "-i",
              raw_path,
              "-c:v",
              "libx264",
              "-pix_fmt",
              "yuv420p",
              "-movflags",
              "+faststart",
              h264_path,
          ],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          timeout=60,
      )
      if os.path.exists(h264_path) and os.path.getsize(h264_path) > 0:
        with open(h264_path, "rb") as f:
          data = f.read()
        os.remove(h264_path)
        return data, f"{base_name}_analyzed.mp4", "video/mp4"
    except Exception:
      pass
    if os.path.exists(h264_path):
      try:
        os.remove(h264_path)
      except Exception:
        pass

  for fourcc_str, ext, mime in [
      ("avc1", ".mp4", "video/mp4"),
      ("vp80", ".webm", "video/webm"),
  ]:
    conv_tfile = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    conv_path = conv_tfile.name
    conv_tfile.close()
    try:
      cap_conv = cv2.VideoCapture(raw_path)
      w = int(cap_conv.get(cv2.CAP_PROP_FRAME_WIDTH))
      h = int(cap_conv.get(cv2.CAP_PROP_FRAME_HEIGHT))
      writer = cv2.VideoWriter(
          conv_path, cv2.VideoWriter_fourcc(*fourcc_str), out_fps, (w, h)
      )
      if writer.isOpened():
        while True:
          ret, frm = cap_conv.read()
          if not ret:
            break
          writer.write(frm)
        writer.release()
        cap_conv.release()
        if os.path.exists(conv_path) and os.path.getsize(conv_path) > 0:
          with open(conv_path, "rb") as f:
            data = f.read()
          os.remove(conv_path)
          return data, f"{base_name}_analyzed{ext}", mime
      else:
        cap_conv.release()
    except Exception:
      pass
    if os.path.exists(conv_path):
      try:
        os.remove(conv_path)
      except Exception:
        pass

  with open(raw_path, "rb") as f:
    data = f.read()
  return data, f"{base_name}_analyzed.mp4", "video/mp4"


# 接続した個人のブラウザセッション内のみに結果を保持（他ユーザーとは完全に分離）
if "analysis_result" not in st.session_state:
  st.session_state.analysis_result = None
if "history" not in st.session_state:
  st.session_state.history = []
if "analyzed_video_bytes" not in st.session_state:
  st.session_state.analyzed_video_bytes = None
if "analyzed_video_name" not in st.session_state:
  st.session_state.analyzed_video_name = "analyzed_video.mp4"
if "analyzed_video_mime" not in st.session_state:
  st.session_state.analyzed_video_mime = "video/mp4"

# 明るく視認性の高いライトモードCSS（スマホ対応含む）
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700&family=Noto+Sans+JP:wght@400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Noto Sans JP', sans-serif;
        color: #1B2E25 !important;
    }

    /* 全体背景 */
    .stApp {
        background-color: #F4F8F6;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* サイドバー */
    section[data-testid="stSidebar"] {
        background-color: #EBF3EF !important;
        border-right: 1px solid #D1E2D9;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {
        color: #1F332A !important;
    }

    /* トップヘッダーバナー */
    .modern-header {
        background: linear-gradient(135deg, #E6F4EC 0%, #D2EBDD 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 6px 18px rgba(27, 67, 50, 0.08);
        border: 1px solid #B7DBC8;
    }
    .header-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #FFFFFF;
        border: 1px solid #95D5B2;
        color: #1B6B46 !important;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        margin-bottom: 0.65rem;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        background-color: #2D9D66;
        border-radius: 50%;
        display: inline-block;
    }
    .modern-title {
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin: 0;
        color: #123324 !important;
    }
    .modern-sub {
        font-size: 0.92rem;
        color: #355948 !important;
        margin-top: 0.4rem;
    }

    /* カードコンテナ */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border-radius: 14px !important;
        border: 1px solid #D5E3DC !important;
        box-shadow: 0 4px 16px rgba(27, 67, 50, 0.06) !important;
        padding: 0.9rem !important;
    }

    /* セクション見出し */
    .sec-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.05rem;
        font-weight: 700;
        color: #143625 !important;
        margin-bottom: 0.85rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid #E2EDE7;
    }

    /* ラジオボタンの文字 */
    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] label span {
        color: #1B2E25 !important;
        font-weight: 600 !important;
        font-size: 0.98rem !important;
    }

    /* タブ（「動画ファイル」「YouTube URL」） */
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] span,
    button[data-baseweb="tab"] div {
        color: #526B5F !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[data-baseweb="tab"][aria-selected="true"] span {
        color: #1B6B46 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #2D6A4F !important;
    }

    /* キャプション・ラベル類 */
    div[data-testid="stCaptionContainer"] p,
    label[data-testid="stWidgetLabel"] p {
        color: #466154 !important;
        font-size: 0.9rem !important;
    }

    /* ファイルアップロード枠 */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #F7FBF9 !important;
        border: 1.5px dashed #8FB8A4 !important;
        border-radius: 10px !important;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] div {
        color: #2A4236 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #E6F4EC !important;
        color: #143625 !important;
        border: 1px solid #95C5AD !important;
        font-weight: 600 !important;
    }

    /* テキスト入力欄 */
    div[data-testid="stTextInput"] div[data-baseweb="input"],
    div[data-testid="stTextInput"] div[data-baseweb="base-input"],
    div[data-testid="stTextInput"] input {
        background-color: #FFFFFF !important;
        color: #1B2E25 !important;
        -webkit-text-fill-color: #1B2E25 !important;
    }
    div[data-testid="stTextInput"] div[data-baseweb="input"] {
        border: 1px solid #B7D1C4 !important;
        border-radius: 8px !important;
    }
    div[data-testid="stTextInput"] input::placeholder {
        color: #7D9689 !important;
        -webkit-text-fill-color: #7D9689 !important;
        opacity: 1 !important;
    }

    /* アラート・エラーボックス */
    div[data-testid="stAlert"] {
        background-color: #F0F7F4 !important;
        border: 1px solid #C2DACD !important;
        color: #1B2E25 !important;
    }
    div[data-testid="stAlert"] p {
        color: #1B2E25 !important;
    }

    /* 詳細所見カード */
    .report-detail-card {
        background-color: #F8FBF9;
        border: 1px solid #C9DFD3;
        border-left: 4px solid #2D6A4F;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0 1.1rem 0;
        font-size: 0.9rem;
        line-height: 1.65;
        color: #1B2E25 !important;
    }
    .report-detail-card.warn {
        background-color: #FFFDF7;
        border-color: #E8D5A7;
        border-left-color: #D9822B;
    }
    .report-detail-card.danger {
        background-color: #FFF9F8;
        border-color: #EBC3BC;
        border-left-color: #D9531E;
    }
    .report-detail-item {
        margin-bottom: 0.45rem;
        color: #1B2E25 !important;
    }
    .report-detail-item:last-child {
        margin-bottom: 0;
    }

    /* アクションボタン・ダウンロードボタン */
    div.stButton > button,
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #2D6A4F 0%, #40916C 100%);
        color: #FFFFFF !important;
        font-weight: 700;
        border: 1px solid #2D6A4F;
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        font-size: 0.98rem;
        letter-spacing: 0.04em;
        width: 100%;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
        border-color: #1B4332;
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(45, 106, 79, 0.25);
        color: #FFFFFF !important;
    }

    /* カスタムKPIカード */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 1rem 0;
    }
    .kpi-box {
        background: #F7FBF9;
        border: 1px solid #D5E3DC;
        border-radius: 10px;
        padding: 1rem 1.1rem;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #4A6357 !important;
        margin-bottom: 0.3rem;
    }
    .kpi-val-safe {
        font-size: 1.65rem;
        font-weight: 700;
        color: #168A53 !important;
    }
    .kpi-val-danger {
        font-size: 1.65rem;
        font-weight: 700;
        color: #D9531E !important;
    }
    .kpi-val-neutral {
        font-size: 1.65rem;
        font-weight: 700;
        color: #1B2E25 !important;
    }

    /* スマホ画面向けの表示調整 */
    @media (max-width: 768px) {
        .modern-header {
            padding: 1.2rem 1.3rem;
        }
        .modern-title {
            font-size: 1.35rem;
        }
        .kpi-grid {
            grid-template-columns: 1fr;
            gap: 8px;
        }
        .kpi-box {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.8rem 1rem;
        }
        .kpi-label {
            margin-bottom: 0;
        }
        .kpi-val-safe, .kpi-val-danger, .kpi-val-neutral {
            font-size: 1.35rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
  return YOLO("yolo11n-pose.pt")


def is_holding_tool_fast(kpts):
  l_shoulder, r_shoulder = kpts[5], kpts[6]
  l_wrist, r_wrist = kpts[9], kpts[10]
  l_hip, r_hip = kpts[11], kpts[12]

  if l_wrist[0] <= 0 or r_wrist[0] <= 0:
    return False

  shoulder_width = abs(l_shoulder[0] - r_shoulder[0])
  if shoulder_width < 10:
    return False

  wrist_dist = np.hypot(l_wrist[0] - r_wrist[0], l_wrist[1] - r_wrist[1])
  if wrist_dist < shoulder_width * 0.25 or wrist_dist > shoulder_width * 3.0:
    return False

  hip_y = max(l_hip[1], r_hip[1])
  if hip_y > 0 and (
      l_wrist[1] > hip_y + shoulder_width * 0.5
      and r_wrist[1] > hip_y + shoulder_width * 0.5
  ):
    return False

  return True


with st.sidebar:
  st.markdown(
      """
    <div style="padding: 0.5rem 0 1rem 0;">
        <div style="font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em; color: #2D6A4F;">FIELD ANALYTICS</div>
        <div style="font-size: 1.35rem; font-weight: 700; color: #123324;">ForestSafe</div>
    </div>
    """,
      unsafe_allow_html=True,
  )
  st.divider()
  st.markdown("**評価アルゴリズム基準**")
  st.markdown(
      """
    <div style="font-size: 0.86rem; line-height: 1.65; color: #2A4236;">
        <p><strong style="color:#123324;">01 / チェンソー作業</strong><br>機材保持中、手首座標が肩ラインより上方へ上がった場合に危険姿勢と判定します。</p>
        <p><strong style="color:#123324;">02 / 刈払機作業</strong><br>機材保持中、右手首が腰ラインより大きく右側へ振り抜かれた場合に危険姿勢と判定します。</p>
        <p><strong style="color:#123324;">03 / 稼働区間フィルタ</strong><br>両手首と体幹の距離から機材保持中のみを自動抽出し、移動・待機シーンを除外します。</p>
        <p><strong style="color:#123324;">04 / プライバシー保護</strong><br>動画・診断履歴は操作中の端末画面内のみに保持され、他の利用者には一切公開されません。</p>
    </div>
    """,
      unsafe_allow_html=True,
  )
  st.divider()

  if (
      st.session_state.analysis_result is not None
      or len(st.session_state.history) > 0
  ):
    if st.button("画面内の履歴をリセット"):
      st.session_state.analysis_result = None
      st.session_state.history = []
      st.session_state.analyzed_video_bytes = None
      st.rerun()

st.markdown(
    """
<div class="modern-header">
    <div>
        <div class="header-badge"><span class="status-dot"></span>POSE ESTIMATION // ACTIVE</div>
        <div class="modern-title">農林作業 安全フォーム診断システム</div>
        <div class="modern-sub">骨格座標解析と稼働フィルタリングによる作業姿勢の定量評価</div>
    </div>
    <div style="opacity: 0.95;">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 2L7 9h3l-4 6h4l-3 5h10l-3-5h4l-4-6h3L12 2z"/>
            <line x1="12" y1="20" x2="12" y2="23"/>
        </svg>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([1, 1.35], gap="large")

video_path = None
video_name = "未指定"
is_uploaded_temp = False

with col_left:
  with st.container(border=True):
    st.markdown(
        """
        <div class="sec-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
            </svg>
            <span>01. 対象機材の選択</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tool_type = st.radio(
        "診断する機材モード",
        ["チェンソー", "刈払機（草刈機）"],
        horizontal=True,
        label_visibility="collapsed",
    )

  with st.container(border=True):
    st.markdown(
        """
        <div class="sec-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
            </svg>
            <span>02. 映像データの入力</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tab1, tab2 = st.tabs(["動画ファイル", "YouTube URL"])

    with tab1:
      uploaded_file = st.file_uploader(
          "MP4 / MOV / AVI 形式に対応", type=["mp4", "mov", "avi"]
      )
      if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        tfile.close()
        video_path = tfile.name
        video_name = uploaded_file.name
        is_uploaded_temp = True
        st.caption(f"セット完了: {uploaded_file.name}")

    with tab2:
      youtube_url = st.text_input(
          "YouTubeのURLを貼り付けてEnterを押してください",
          placeholder="https://www.youtube.com/watch?v=...",
          key="yt_url_input",
      )
      if youtube_url and youtube_url.strip():
        with st.spinner("YouTubeから映像データを取得しています..."):
          fetched_path, normalized_url, err_msg = fetch_youtube_video(
              youtube_url
          )
        if fetched_path:
          video_path = fetched_path
          video_name = normalized_url
          st.success(f"映像データの準備が完了しました（{normalized_url}）")
        else:
          st.error(
              "YouTube側の制限により自動取得できませんでした。お手数ですが動画をMP4として保存し、「動画ファイル」タブからアップロードしてください。"
          )
          if err_msg:
            with st.expander("エラー詳細"):
              st.code(err_msg)

  if video_path is not None:
    start_btn = st.button("解析を実行する")
  else:
    start_btn = False
    st.caption("映像データをセットすると解析ボタンが有効になります。")

with col_right:
  with st.container(border=True):
    st.markdown(
        """
        <div class="sec-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
            </svg>
            <span>03. 解析モニター・診断レポート</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if start_btn and video_path is not None:
      model = load_model()
      cap = cv2.VideoCapture(video_path)

      progress_text = st.empty()
      progress_bar = st.progress(0)
      st_frame = st.empty()

      total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
      orig_fps = cap.get(cv2.CAP_PROP_FPS)
      if orig_fps is None or orig_fps <= 0:
        orig_fps = 30.0

      frame_count = 0
      skip_frames = 8
      out_fps = max(orig_fps / skip_frames, 1.0)

      # 解析済み動画の一時出力設定
      out_tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
      out_video_path = out_tfile.name
      out_tfile.close()
      video_writer = None

      safe_frames = 0
      danger_frames = 0
      standby_frames = 0
      danger_secs = []
      last_annotated_frame = None

      while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
          break

        frame_count += 1
        if frame_count % skip_frames != 0:
          continue

        if total_frames > 0:
          percent = min(int((frame_count / total_frames) * 100), 100)
          progress_bar.progress(percent)
          progress_text.caption(f"解析進行度: {percent}%")

        h, w = frame.shape[:2]
        if w > 480:
          scale = 480 / w
          frame = cv2.resize(frame, (480, int(h * scale)))

        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()

        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
          kpts = results[0].keypoints.xy[0].cpu().numpy()
          if len(kpts) >= 13:
            if is_holding_tool_fast(kpts):
              l_shoulder, r_shoulder = kpts[5], kpts[6]
              l_wrist, r_wrist = kpts[9], kpts[10]
              l_hip, r_hip = kpts[11], kpts[12]

              is_danger = False
              if tool_type == "チェンソー":
                if (
                    l_wrist[1] > 0
                    and l_shoulder[1] > 0
                    and l_wrist[1] < l_shoulder[1]
                ) or (
                    r_wrist[1] > 0
                    and r_shoulder[1] > 0
                    and r_wrist[1] < r_shoulder[1]
                ):
                  is_danger = True
              else:
                if (
                    r_wrist[0] > 0
                    and r_hip[0] > 0
                    and r_wrist[0] < r_hip[0] - 25
                ):
                  is_danger = True

              if is_danger:
                danger_frames += 1
                status_text = "DANGER"
                color = (0, 0, 255)
                cur_sec = frame_count / orig_fps
                if not danger_secs or (cur_sec - danger_secs[-1]) >= 2.0:
                  danger_secs.append(cur_sec)
              else:
                safe_frames += 1
                status_text = "SAFE"
                color = (0, 200, 0)
            else:
              standby_frames += 1
              status_text = "STANDBY"
              color = (180, 180, 180)

            cv2.putText(
                annotated_frame,
                status_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )

        if video_writer is None:
          out_h, out_w = annotated_frame.shape[:2]
          fourcc = cv2.VideoWriter_fourcc(*"mp4v")
          video_writer = cv2.VideoWriter(
              out_video_path, fourcc, out_fps, (out_w, out_h)
          )
        video_writer.write(annotated_frame)

        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        last_annotated_frame = annotated_frame_rgb
        st_frame.image(
            annotated_frame_rgb, channels="RGB", use_container_width=True
        )

      cap.release()
      if video_writer is not None:
        video_writer.release()

      # Chromebook・スマホで再生できる形式へ変換してメモリへ読み込み、一時ファイルを即時削除
      if os.path.exists(out_video_path) and os.path.getsize(out_video_path) > 0:
        if video_name.startswith("http"):
          base_name = "youtube_video"
        else:
          base_name = os.path.splitext(video_name)[0]
        video_bytes, save_name, save_mime = convert_to_playable_video(
            out_video_path, base_name, out_fps
        )
        st.session_state.analyzed_video_bytes = video_bytes
        st.session_state.analyzed_video_name = save_name
        st.session_state.analyzed_video_mime = save_mime
      else:
        st.session_state.analyzed_video_bytes = None

      if os.path.exists(out_video_path):
        try:
          os.remove(out_video_path)
        except Exception:
          pass

      if is_uploaded_temp and video_path and os.path.exists(video_path):
        try:
          os.remove(video_path)
        except Exception:
          pass

      progress_bar.progress(100)
      progress_text.caption("解析進行度: 100%（完了）")

      jst = timezone(timedelta(hours=9))
      now_str = datetime.now(jst).strftime("%Y-%m-%d %H:%M:%S")

      danger_times = [f"{int(s // 60)}:{int(s % 60):02d}" for s in danger_secs]
      total_detected = safe_frames + danger_frames
      if total_detected > 0:
        safe_rate = (safe_frames / total_detected) * 100
        danger_rate = (danger_frames / total_detected) * 100
        st.session_state.analysis_result = {
            "tool_type": tool_type,
            "safe_rate": safe_rate,
            "danger_rate": danger_rate,
            "safe_frames": safe_frames,
            "danger_frames": danger_frames,
            "standby_frames": standby_frames,
            "total_detected": total_detected,
            "danger_times": danger_times,
            "last_frame": last_annotated_frame,
        }
        new_record = {
            "診断日時": now_str,
            "映像ファイル": video_name,
            "対象機材": tool_type,
            "安全フォーム率 (%)": round(safe_rate, 1),
            "危険フォーム率 (%)": round(danger_rate, 1),
            "有効作業コマ": total_detected,
            "除外コマ": standby_frames,
        }
      else:
        st.session_state.analysis_result = "no_tool_or_person"
        new_record = {
            "診断日時": now_str,
            "映像ファイル": video_name,
            "対象機材": tool_type,
            "安全フォーム率 (%)": 0.0,
            "危険フォーム率 (%)": 0.0,
            "有効作業コマ": 0,
            "除外コマ": standby_frames,
        }

      st.session_state.history.insert(0, new_record)

    res = st.session_state.analysis_result
    if res == "no_tool_or_person":
      st.warning("映像内から対象機材を保持した作業姿勢が検出されませんでした。")
      if st.session_state.analyzed_video_bytes is not None:
        st.download_button(
            label="骨格解析済みの動画をダウンロード",
            data=st.session_state.analyzed_video_bytes,
            file_name=st.session_state.analyzed_video_name,
            mime=st.session_state.analyzed_video_mime,
        )
    elif res is not None:
      if not start_btn and res["last_frame"] is not None:
        st.image(
            res["last_frame"],
            caption=f"最終解析フレーム（{res['tool_type']}）",
            channels="RGB",
            use_container_width=True,
        )

      st.markdown(
          f"""
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-label">安全フォーム率</div>
                    <div class="kpi-val-safe">{res['safe_rate']:.1f}<span style="font-size:0.95rem;"> %</span></div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">危険フォーム率</div>
                    <div class="kpi-val-danger">{res['danger_rate']:.1f}<span style="font-size:0.95rem;"> %</span></div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">非作業除外コマ</div>
                    <div class="kpi-val-neutral">{res['standby_frames']}<span style="font-size:0.95rem;"> コマ</span></div>
                </div>
            </div>
            """,
          unsafe_allow_html=True,
      )

      st.progress(int(res["safe_rate"]))

      total_det = res.get(
          "total_detected", res["safe_frames"] + res["danger_frames"]
      )
      d_times = res.get("danger_times", [])
      if len(d_times) == 0:
        times_str = "なし"
      elif len(d_times) <= 5:
        times_str = "、".join(d_times) + " 付近"
      else:
        times_str = (
            "、".join(d_times[:5]) + f" 付近 ほか（計{len(d_times)}箇所）"
        )

      if res["tool_type"] == "チェンソー":
        cause_txt = "手首座標が肩ラインより上方へ上がった姿勢（高所保持）"
        risk_txt = "キックバック（跳ね返り）発生時にガイドバーが顔面・頭部・首元へ向かう重大事故や、腕の疲労による機材制御不能のリスクがあります。"
        advice_txt = "ガイドバーを肩ラインより低く保ち、脇を締めて腰〜胸の高さで構えてください。高い位置の枝打ちは無理な体勢で行わず、足場の確保や専用器具を使用しましょう。"
      else:
        cause_txt = (
            "右手首が腰ラインより大きく右側へ振り抜かれた姿勢（過大な振り幅）"
        )
        risk_txt = "刈刃を右方向へ振り過ぎることで体の軸が崩れて転倒するリスクや、障害物への接触によるキックバック（跳ね返り）の危険が高まります。"
        advice_txt = "刈り幅を広げすぎず、体の正面〜左方向（右から左への基本動作）の範囲で操作し、右後方へ大きく振り抜かないよう意識してください。"

      if res["danger_rate"] >= 30.0:
        st.error(
            f"総合判定【要改善】：作業区間の {res['danger_rate']:.1f}%（{res['danger_frames']} / {total_det}コマ）で危険姿勢が検出されました。"
        )
        st.markdown(
            f"""
                <div class="report-detail-card danger">
                    <div class="report-detail-item"><strong>・検出された姿勢：</strong>{cause_txt}</div>
                    <div class="report-detail-item"><strong>・主な発生タイミング：</strong>{times_str}</div>
                    <div class="report-detail-item"><strong>・想定される労災リスク：</strong>{risk_txt}</div>
                    <div class="report-detail-item"><strong>・具体的な改善指導：</strong>{advice_txt}</div>
                </div>
                """,
            unsafe_allow_html=True,
        )
      elif res["danger_rate"] > 0:
        st.warning(
            f"総合判定【一部注意】：作業区間の一部（{res['danger_rate']:.1f}% / {res['danger_frames']}コマ）で危険姿勢が確認されました。"
        )
        st.markdown(
            f"""
                <div class="report-detail-card warn">
                    <div class="report-detail-item"><strong>・検出された姿勢：</strong>{cause_txt}</div>
                    <div class="report-detail-item"><strong>・主な発生タイミング：</strong>{times_str}</div>
                    <div class="report-detail-item"><strong>・想定される労災リスク：</strong>{risk_txt}</div>
                    <div class="report-detail-item"><strong>・具体的な改善指導：</strong>{advice_txt}</div>
                </div>
                """,
            unsafe_allow_html=True,
        )
      else:
        st.success(
            f"総合判定【良好】：全有効作業区間（{total_det}コマ）を通じて安全な作業フォームが維持されています。"
        )
        if res["tool_type"] == "チェンソー":
          good_txt = "作業中すべての区間で手首位置が肩ライン以下に保たれており、キックバックリスクの低い安定した構えが維持されています。引き続き現在の姿勢を継続してください。"
        else:
          good_txt = "作業中すべての区間で右方向への過度な振り抜きは見られず、体の正面で安定した刈り払い動作が維持されています。引き続き現在の姿勢を継続してください。"
        st.markdown(
            f"""
                <div class="report-detail-card">
                    <div class="report-detail-item"><strong>・診断サマリー：</strong>有効作業 {total_det}コマ中、危険姿勢 0コマ（移動・待機シーン {res['standby_frames']}コマは自動除外）</div>
                    <div class="report-detail-item"><strong>・評価コメント：</strong>{good_txt}</div>
                </div>
                """,
            unsafe_allow_html=True,
        )

      if st.session_state.analyzed_video_bytes is not None:
        st.download_button(
            label="骨格解析済みの動画をダウンロード",
            data=st.session_state.analyzed_video_bytes,
            file_name=st.session_state.analyzed_video_name,
            mime=st.session_state.analyzed_video_mime,
        )
    else:
      st.markdown(
          """
            <div style="text-align:center; padding: 5.5rem 1rem; color: #355948; background-color: #F7FBF9; border-radius: 10px; border: 1px dashed #9EC4B2;">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" stroke-width="1.6" style="margin-bottom: 0.75rem;">
                    <rect x="2" y="3" width="20" height="14" rx="2" ry="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/>
                </svg>
                <div style="font-size: 1rem; font-weight: 700; color: #123324; margin-bottom: 0.35rem;">解析スタンバイ</div>
                <div style="font-size: 0.88rem; color: #4A6357;">左側のパネルから対象機材と映像データを指定し、「解析を実行する」を選択してください。</div>
            </div>
            """,
          unsafe_allow_html=True,
      )

if len(st.session_state.history) > 0:
  st.markdown("<br>", unsafe_allow_html=True)
  with st.container(border=True):
    st.markdown(
        """
        <div class="sec-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2D6A4F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>
            </svg>
            <span>診断履歴（この端末の画面内のみ表示）</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    df_history = pd.DataFrame(st.session_state.history)
    st.dataframe(df_history, use_container_width=True, hide_index=True)

    csv_data = df_history.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="自分の端末にCSV形式で保存",
        data=csv_data,
        file_name="forest_safety_history.csv",
        mime="text/csv",
    )
