# 😊 오늘의 기분 진단 AI (Today's Mood AI)

사용자의 얼굴 표정을 실시간 웹캠 또는 이미지로 분석하여 대표 감정을 진단하고, 그에 맞는 **자연스러운 한국어 음성 응원**과 **맞춤 추천곡(유튜브 자동 재생)**을 제공하는 로컬 웹 애플리케이션입니다.

## ✨ 주요 기능 및 개선 사항

### 1. 실전 환경 인식률 개선 (전처리 및 추론 고도화)
- **얼굴 영역 자동 검출:** OpenCV Haar Cascade를 활용해 전체 이미지에서 얼굴 영역만 정확히 추출하고 바운딩 박스로 시각화
- **조명 보정 (CLAHE):** 다양한 실내·웹캠 조명 환경에서도 표정 특징이 뚜렷하도록 적응형 히스토그램 평활화(`CLAHE`) 적용
- **추론 안정화 (TTA):** `TenCrop` 기반 Test-Time Augmentation을 적용해 10개 영역의 예측 확률을 평균 내어 단일 크롭 대비 예측 안정성 향상

### 2. 단순 감정 분류기를 넘어선 인터랙티브 케어 서비스
- **Top-3 감정 확률 시각화:** 7가지 감정(Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) 중 상위 3개 감정의 확률 분포를 직관적인 프로그레스 바로 표시
- **자연스러운 신경망 음성 응원 (`edge-tts`):** 단순 텍스트 출력이나 기계음 대신, 감정별 공감·위로 문구를 랜덤 선택해 자연스러운 한국어 음성으로 전달
- **감정별 맞춤 음악 추천 및 자동 재생:** 기분 전환과 공감을 돕는 대중 인기곡 큐레이션과 함께, **음성 응원이 종료되면 유튜브 추천곡이 자동으로 재생**되도록 연동

### 3. Streamlit 기반 웹 UI 및 프라이버시 보호
- **사용자 친화적 웹 인터페이스:** 기존 터미널(CLI) 실행 방식에서 벗어나 브라우저 기반의 직관적인 UI로 개선 (키보드 `Space` 바 즉시 촬영 지원)
- **로컬 환경 프라이버시 보장:** 모든 얼굴 영상 분석이 사용자 로컬 PC(`localhost`) 메모리 내에서만 처리되며 외부 서버로 전송·저장되지 않음

## 🛠️ 설치 및 실행 방법

### 1. 저장소 클론 및 폴더 이동
```bash
git clone https://github.com/dongwan0508/today-mood-ai.git
cd today-mood-ai
```

### 2. 필수 패키지 설치
```bash
pip install torch torchvision opencv-python pillow numpy streamlit edge-tts
```

### 3. 웹 애플리케이션 실행
```bash
streamlit run today_mood.py
```
실행 후 브라우저가 열리면 **웹캠 촬영(스페이스바)** 또는 **사진 파일 업로드**를 통해 바로 사용할 수 있습니다.

## 📚 참고 코드 (Reference)
- **원본 베이스 코드:** [https://github.com/anhtuan85/Facial-expression-recognition](https://github.com/anhtuan85/Facial-expression-recognition)
- **활용 범위:** 원본 저장소의 FER2013 기반 학습/모델 구조를 베이스로 활용하여, 실제 웹캠·이미지 추론을 위한 전처리 파이프라인, 음성 합성, 유튜브 추천 연동 및 Streamlit 웹 서비스를 새롭게 구현했습니다.