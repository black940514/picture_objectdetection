# YOLOv8 간단한 파인튜닝 가이드 (주니어 수준)

CUDA GPU를 사용하여 YOLOv8 모델을 쉽게 학습하는 방법입니다.

## 🚀 빠른 시작

### 1단계: 데이터 준비
```bash
# AIHub 데이터를 YOLO 형식으로 변환
python aihub_to_yolo_converter.py
```

### 2단계: 학습 실행
```bash
# 간단한 학습 (Windows)
train_simple.bat

# 또는 직접 실행
python yolov8_train_simple.py
```

## 📋 필요 조건

### GPU 요구사항
- **NVIDIA GPU** (GTX 1060 이상 권장)
- **CUDA 11.0 이상** 설치
- **최소 4GB GPU 메모리**

### 소프트웨어 설치
```bash
# 필수 패키지 설치
pip install ultralytics torch torchvision

# 또는 requirements.txt 사용
pip install -r requirements.txt
```

## ⚙️ 학습 설정 (자동)

코드가 자동으로 설정하는 값들:
- **모델**: YOLOv8n (가장 빠름)
- **에포크**: 50 (적당한 수준)
- **배치 크기**: 8 (GPU 메모리에 맞춤)
- **이미지 크기**: 640x640
- **Early Stopping**: 20 에포크 (성능 개선 없으면 중단)

## 📊 결과 확인

학습 완료 후 다음 파일들을 확인할 수 있습니다:

```
runs/train/yolov8n_simple/
├── weights/
│   ├── best.pt      # 최고 성능 모델
│   └── last.pt      # 마지막 모델
├── results.png      # 학습 그래프
├── confusion_matrix.png  # 혼동 행렬
└── ...
```

## 🔧 문제 해결

### GPU 인식 안됨
```bash
# CUDA 설치 확인
python -c "import torch; print(torch.cuda.is_available())"

# GPU 정보 확인
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### 메모리 부족 오류
- 배치 크기를 4로 줄이기
- 이미지 크기를 416으로 줄이기

### 학습이 너무 오래 걸림
- 에포크 수를 30으로 줄이기
- YOLOv8n 대신 더 작은 모델 사용

## 📈 성능 개선 팁

### 1. 더 좋은 성능을 원한다면
```python
# yolov8_train_simple.py에서 설정 변경
'epochs': 100,        # 에포크 증가
'batch': 16,          # 배치 크기 증가 (GPU 메모리 여유시)
```

### 2. 더 큰 모델 사용
```python
# YOLOv8s 사용 (더 정확하지만 느림)
model = YOLO('yolov8s.pt')
```

### 3. 데이터 증강
```python
# 학습 설정에 추가
'mosaic': 1.0,        # 모자이크 증강
'mixup': 0.1,         # 믹스업 증강
```

## 🎯 예상 결과

- **학습 시간**: 2-4시간 (GPU 성능에 따라)
- **예상 mAP50**: 0.6-0.8 (데이터 품질에 따라)
- **모델 크기**: 약 6MB (YOLOv8n)

## 📞 도움말

문제가 발생하면:
1. GPU 드라이버 업데이트
2. CUDA 재설치
3. 배치 크기 줄이기
4. 에러 메시지 확인

Happy Training! 🎉 