import asyncio
import base64
import os
import random
import re
import urllib.parse
import urllib.request

import cv2
import edge_tts
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models import build_model

# 페이지 기본 설정 (화면 크기를 아담하게 가운데 정렬)
st.set_page_config(
    page_title="오늘의 기분 진단 AI",
    page_icon="😊",
    layout="centered",
)

# 웹캠 미리보기 크기 축소 CSS
st.markdown(
    """
    <style>
    [data-testid="stCameraInput"] {
        max-width: 360px;
        margin: 0 auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 자연스러운 한국어 신경망 음성 ("ko-KR-SunHiNeural": 여성 / "ko-KR-InJoonNeural": 남성)
VOICE_NAME = "ko-KR-SunHiNeural"
WEIGHTS_PATH = "best_resnet18.pth"

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

EMOTION_KR = {
    "Angry": "화남 😠",
    "Disgust": "불쾌함 😒",
    "Fear": "불안/두려움 😨",
    "Happy": "행복함 😊",
    "Sad": "슬픔 😢",
    "Surprise": "놀람 😲",
    "Neutral": "평온/무표정 😐",
}

CHEERING_MESSAGES = {
    "Angry": [
        "오늘 많이 답답하고 열받는 일이 있었나 봐요. 잠깐 숨 좀 고르고, 시원한 물 한 잔 마시면서 머리 좀 식혀봐요.",
        "표정 보니까 꽤 화나는 일이 있었나 보네요. 지금은 그냥 다 내려놓고 잠깐만 쉬어가요.",
        "많이 속상하고 짜증 났겠어요. 억지로 참지 말고, 신나는 노래 들으면서 기분 좀 풀어봐요.",
        "오늘 스트레스가 꽤 쌓였나 보네요. 신경 쓰이는 건 잠깐 잊고, 지금은 본인만 생각하기로 해요.",
    ],
    "Disgust": [
        "뭔가 기분 별로인 일이 있었나 봐요. 찝찝한 건 훌훌 털어버리고 맛있는 거라도 먹으면서 기분 전환해요.",
        "오늘 좀 영 마음에 안 드는 순간이 있었군요. 안 좋은 기분은 빨리 잊어버리는 게 최고예요.",
        "표정이 살짝 굳어있네요. 싫은 생각은 잠깐 접어두고, 상쾌한 노래 들으면서 환기 좀 해봐요.",
        "기분 언짢은 일이 있었더라도 너무 오래 담아두지 마요. 금방 또 좋은 일 생길 거예요.",
    ],
    "Fear": [
        "지금 좀 긴장되거나 걱정되는 일이 있나요? 지금까지 잘 해왔으니까 이번에도 분명 괜찮을 거예요.",
        "조금 불안해 보이는데, 어깨에 힘 살짝 빼고 심호흡 한 번 해봐요. 생각보다 다 잘 풀릴 거예요.",
        "잘 해내고 싶어서 더 떨리는 거잖아요. 너무 부담 갖지 말고, 하던 대로 천천히 가면 돼요.",
        "혼자 너무 애쓰지 않아도 괜찮아요. 지금까지 쌓아온 게 있으니까, 스스로를 좀 더 믿어봐요.",
    ],
    "Happy": [
        "와, 표정 진짜 밝네요! 오늘 좋은 일 있으셨나 봐요. 이 기분 끝까지 쭉 이어갔으면 좋겠어요.",
        "환하게 웃고 계시니까 저까지 기분이 좋아지네요. 오늘 하루 정말 멋진 일들만 가득하길 바랄게요!",
        "지금 기분 완전 좋아 보이는데요? 이 에너지 그대로 오늘 하고 싶은 거 다 즐겨봐요.",
        "웃는 모습이 정말 보기 좋아요. 오늘 이 좋은 기분 오래오래 기억에 남았으면 좋겠네요.",
    ],
    "Sad": [
        "오늘 하루가 좀 많이 버거웠나 봐요. 굳이 괜찮은 척 안 해도 되니까, 오늘은 그냥 푹 쉬어가요.",
        "마음이 좀 무거워 보여요. 힘든 날엔 너무 무리하지 말고, 따뜻한 거 마시면서 스스로를 좀 토닥여줘요.",
        "조금 지치고 우울한 날이네요. 그래도 오늘 하루 잘 버텨낸 것만으로도 진짜 잘하고 있는 거예요.",
        "표정이 살짝 처져 보여요. 힘든 순간도 결국엔 지나가니까, 오늘은 노래 들으면서 마음 좀 달래봐요.",
    ],
    "Surprise": [
        "어, 깜짝 놀랄 일이 있으셨나요? 예상치 못한 순간도 기분 좋은 반전으로 이어졌으면 좋겠네요!",
        "눈이 동그래질 만큼 놀라운 일이 있었나 봐요. 두근거리는 기분이 좋은 에너지로 바뀌길 바랄게요.",
        "뜻밖의 상황이 생겼나 보네요. 잠깐 숨 고르고 천천히 살펴보면 분명 재밌는 일이 펼쳐질 거예요.",
        "오늘 뭔가 신선한 자극이 있었나 봐요! 이 놀라움이 기분 좋은 해프닝으로 남았으면 좋겠어요.",
    ],
    "Neutral": [
        "차분하고 편안해 보이네요. 가끔은 이렇게 별일 없이 잔잔한 하루가 제일 소중한 법이죠.",
        "오늘 컨디션 꽤 안정적인 것 같아요. 지금 이 페이스 그대로 오늘 할 일도 무리 없이 마무리해 봐요.",
        "마음이 차분해서 집중하기 딱 좋은 상태네요. 좋아하는 노래 틀어두고 여유롭게 시간 보내봐요.",
        "군더더기 없이 담백하고 평온한 기분이네요. 오늘 하루도 본인만의 속도로 천천히 잘 보내길 바랄게요.",
    ],
}

POPULAR_SONGS = {
    "Angry": [
        "데이식스 Shoot Me",
        "윤하 사건의 지평선",
        "잔나비 뜨거운 여름밤은 가고 남은 건 볼품없지만",
        "부석순 파이팅 해야지",
    ],
    "Disgust": [
        "아이유 라일락",
        "뉴진스 Attention",
        "레드벨벳 빨간 맛",
        "악뮤 200%",
    ],
    "Fear": [
        "아이유 무릎",
        "이하이 한숨",
        "볼빨간사춘기 나의 사춘기에게",
        "적재 별 보러 가자",
    ],
    "Happy": [
        "데이식스 한 페이지가 될 수 있게",
        "아이유 Blueming",
        "뉴진스 Hype Boy",
        "세븐틴 아주 NICE",
    ],
    "Sad": [
        "아이유 밤편지",
        "폴킴 모든 날 모든 순간",
        "박효신 야생화",
        "멜로망스 선물",
    ],
    "Surprise": [
        "뉴진스 Super Shy",
        "아이브 I AM",
        "데이식스 Welcome to the Show",
        "버스커버스커 벚꽃 엔딩",
    ],
    "Neutral": [
        "폴킴 비",
        "크러쉬 Beautiful",
        "백예린 Square",
        "10CM 폰서트",
    ],
}


@st.cache_resource
def load_fer_model(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("ResNet18", pretrained=False).to(device)
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device


def detect_and_preprocess(pil_image):
    rgb_img = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))

    boxed_img = rgb_img.copy()
    face_detected = False

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        face_gray = gray[y : y + h, x : x + w]
        cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        face_detected = True
    else:
        face_gray = gray

    # CLAHE 명암 대비 보정
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    face_enhanced = clahe.apply(face_gray)
    face_resized = cv2.resize(face_enhanced, (48, 48))

    return Image.fromarray(face_resized), boxed_img, face_detected


def predict_emotion(model, device, face_img):
    transform = transforms.Compose([
        transforms.TenCrop(44),
        transforms.Lambda(lambda crops: torch.stack([
            transforms.Normalize(mean=[0.5], std=[0.5])(transforms.ToTensor()(crop))
            for crop in crops
        ])),
    ])

    inputs = transform(face_img).to(device)
    with torch.no_grad():
        outputs = model(inputs)
        probs = F.softmax(outputs, dim=1).mean(dim=0)
        top3_probs, top3_indices = torch.topk(probs, 3)

    return top3_probs.cpu().numpy(), top3_indices.cpu().numpy()


async def _create_tts_bytes(text):
    communicate = edge_tts.Communicate(text, VOICE_NAME)
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return audio_bytes


def generate_voice_audio(text):
    try:
        return asyncio.run(_create_tts_bytes(text))
    except Exception:
        return None


def get_youtube_video_id(song_name):
    search_query = f"{song_name} audio"
    encoded_query = urllib.parse.quote(search_query)
    search_url = f"https://www.youtube.com/results?search_query={encoded_query}"

    try:
        req = urllib.request.Request(
            search_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            html = response.read().decode("utf-8", errors="ignore")

        video_ids = list(dict.fromkeys(re.findall(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)))
        if video_ids:
            return video_ids[0]
    except Exception:
        pass
    return None


def enable_spacebar_capture():
    """스페이스바를 누르면 웹캠 촬영 버튼이 자동으로 클릭되도록 설정"""
    components.html(
        """
        <script>
        const doc = window.parent.document;
        if (!window.parent.__spaceCaptureBound) {
            window.parent.__spaceCaptureBound = true;
            doc.addEventListener('keydown', function(e) {
                if (e.code === 'Space' && !['INPUT', 'TEXTAREA'].includes(e.target.tagName)) {
                    const btn = doc.querySelector('[data-testid="stCameraInput"] button');
                    if (btn) {
                        e.preventDefault();
                        btn.click();
                    }
                }
            });
        }
        </script>
        """,
        height=0,
    )


def render_voice_and_autoplay_youtube(audio_bytes, video_id):
    """음성 응원이 끝나면 유튜브 영상이 자동으로 재생되도록 연결"""
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8") if audio_bytes else ""
    yt_embed_url = f"https://www.youtube.com/embed/{video_id}?autoplay=1" if video_id else ""

    html_code = f"""
    <div style="font-family: sans-serif;">
        {"<audio id='cheer-audio' controls autoplay style='width: 100%; margin-bottom: 12px;'><source src='data:audio/mp3;base64," + audio_b64 + "' type='audio/mp3'></audio>" if audio_b64 else ""}
        <div id="yt-container" style="text-align: center; background: #f8f9fa; border-radius: 8px; padding: 12px;">
            <p style="font-size: 14px; color: #555; margin: 0;">🔊 음성 응원이 끝나면 추천곡이 자동으로 재생됩니다...</p>
        </div>
    </div>
    <script>
        const audio = document.getElementById('cheer-audio');
        const container = document.getElementById('yt-container');
        const ytUrl = "{yt_embed_url}";

        function startYoutube() {{
            if (ytUrl) {{
                container.style.padding = "0";
                container.innerHTML = '<iframe width="100%" height="260" src="' + ytUrl + '" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen style="border-radius: 8px;"></iframe>';
            }} else {{
                container.innerHTML = '<p style="font-size: 14px; color: #999;">유튜브 영상을 불러오지 못했습니다.</p>';
            }}
        }}

        if (audio) {{
            audio.onended = startYoutube;
            audio.play().catch(() => {{}});
        }} else {{
            startYoutube();
        }}
    </script>
    """
    components.html(html_code, height=340)


def main():
    st.title("😊 오늘의 기분 진단 AI")
    st.caption("표정을 분석해 따뜻한 음성 응원과 기분에 딱 맞는 노래를 추천해 드립니다.")

    if not os.path.exists(WEIGHTS_PATH):
        st.error(f"모델 가중치 파일(`{WEIGHTS_PATH}`)을 찾을 수 없습니다.")
        return

    model, device = load_fer_model(WEIGHTS_PATH)
    enable_spacebar_capture()

    tab1, tab2 = st.tabs(["📷 웹캠으로 바로 찍기", "📁 사진 파일 업로드"])

    uploaded_img = None
    with tab1:
        st.caption("💡 카메라를 보고 표정을 지은 뒤, **스페이스바(Space)**를 누르면 바로 촬영됩니다.")
        cam_photo = st.camera_input("카메라 촬영", label_visibility="collapsed")
        if cam_photo is not None:
            uploaded_img = Image.open(cam_photo)

    with tab2:
        file_photo = st.file_uploader("얼굴이 나온 사진을 올려주세요.", type=["jpg", "jpeg", "png"])
        if file_photo is not None:
            uploaded_img = Image.open(file_photo)

    if uploaded_img is not None:
        st.divider()
        with st.spinner("표정을 분석하고 맞춤 노래를 찾는 중입니다..."):
            face_img, boxed_img, face_detected = detect_and_preprocess(uploaded_img)
            top3_probs, top3_indices = predict_emotion(model, device, face_img)

            top1_emotion = EMOTIONS[top3_indices[0]]
            top1_conf = float(top3_probs[0]) * 100
            cheering_msg = random.choice(CHEERING_MESSAGES[top1_emotion])
            chosen_song = random.choice(POPULAR_SONGS[top1_emotion])

            speech_text = f"{cheering_msg} 지금 듣기 딱 좋은 노래로, {chosen_song} 틀어드릴게요."
            audio_bytes = generate_voice_audio(speech_text)
            video_id = get_youtube_video_id(chosen_song)

        col1, col2 = st.columns([1, 1.3], gap="medium")

        with col1:
            st.subheader("분석된 얼굴")
            st.image(boxed_img, width=240)
            if not face_detected:
                st.caption("※ 얼굴 영역이 자동 검출되지 않아 전체 이미지로 분석했습니다.")

            st.subheader("Top-3 감정 분석")
            for rank in range(3):
                emo = EMOTIONS[top3_indices[rank]]
                prob = float(top3_probs[rank])
                st.write(f"**{rank + 1}위. {EMOTION_KR[emo]}** ({prob * 100:.1f}%)")
                st.progress(min(max(prob, 0.0), 1.0))

        with col2:
            st.subheader(f"대표 감정: {EMOTION_KR[top1_emotion]} ({top1_conf:.1f}%)")
            st.info(f"💬 **응원의 한마디**\n\n{cheering_msg}")

            st.subheader(f"🎵 오늘의 추천곡: {chosen_song}")
            render_voice_and_autoplay_youtube(audio_bytes, video_id)
            if video_id:
                st.caption(f"[유튜브에서 직접 열기](https://www.youtube.com/watch?v={video_id})")


if __name__ == "__main__":
    main()