# AIHub JSON → YOLO 변환 스크립트

AIHub의 아동 미술심리 진단 데이터를 YOLO 학습용 포맷으로 변환하는 스크립트입니다.

## 기능

- ✅ AIHub JSON → YOLO 포맷 변환
- ✅ bbox 정보 추출 및 좌표 변환
- ✅ 클래스 이름을 index로 매핑
- ✅ 이미지 path 연결 및 복사
- ✅ 이미지/라벨 매칭 유효성 검사
- ✅ 존재하지 않는 path, 잘못된 bbox filtering
- ✅ YOLO dataset.yaml 자동 생성

## 클래스 정보

총 28개 클래스:
- **나무 관련 (14개)**: 나무전체, 기둥, 수관, 가지, 뿌리, 나뭇잎, 꽃, 열매, 그네, 새, 다람쥐, 구름, 달, 별
- **집 관련 (14개)**: 집전체, 지붕, 집벽, 문, 창문, 굴뚝, 연기, 울타리, 길, 연못, 산, 나무, 잔디, 태양

## 설치

```bash
pip install -r requirements.txt
```

## 사용법

### 기본 실행
```bash
python aihub_to_yolo_converter.py
```

### 옵션 지정
```bash
# 경로 지정
python aihub_to_yolo_converter.py --base-path "데이터경로" --output-path "출력경로"

# 유효성 검사만 실행
python aihub_to_yolo_converter.py --validate-only
```

### Jupyter Notebook 사용
```python
# data_preprocessing.ipynb 파일을 실행하세요
```

## 출력 구조

```
yolo_dataset/
├── dataset.yaml
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

## 유효성 검사

스크립트는 다음 항목들을 자동으로 검사합니다:

- 이미지 파일 존재 여부
- bbox 좌표 유효성 (0~1 범위, 이미지 경계 내)
- 클래스 ID 유효성
- 이미지-라벨 파일 매칭
- 라벨 파일 형식 검증

## 예시 출력

```
AIHub JSON → YOLO 변환 시작
기본 경로: 266.AI 기반 아동 미술심리 진단을 위한 그림 데이터 구축/01-1.정식개방데이터
출력 경로: yolo_dataset
총 클래스 수: 28

Training 데이터 처리 중...
나무 Training: 100%|██████████| 11197/11197 [02:30<00:00, 74.65it/s]
집 Training: 100%|██████████| 11197/11197 [02:25<00:00, 77.12it/s]

Validation 데이터 처리 중...
나무 Validation: 100%|██████████| 1397/1397 [00:18<00:00, 75.39it/s]
집 Validation: 100%|██████████| 1397/1397 [00:18<00:00, 76.50it/s]

=== 변환 결과 ===

TRAIN:
  성공: 22394
  에러: 0
  건너뜀: 0
  유효한 bbox: 156758
  유효하지 않은 bbox: 23

VAL:
  성공: 2794
  에러: 0
  건너뜀: 0
  유효한 bbox: 19558
  유효하지 않은 bbox: 3

변환 완료! 출력 경로: /path/to/yolo_dataset
```

## 주의사항

1. **메모리 사용량**: 대용량 데이터셋 처리 시 충분한 메모리가 필요합니다.
2. **디스크 공간**: 원본 이미지가 복사되므로 충분한 디스크 공간이 필요합니다.
3. **경로 설정**: Windows 환경에서 경로 구분자를 확인하세요.

## 문제 해결

### 일반적인 오류

1. **이미지 파일 없음**: 원본 데이터 경로를 확인하세요.
2. **권한 오류**: 출력 디렉토리에 쓰기 권한이 있는지 확인하세요.
3. **메모리 부족**: 배치 처리로 나누어 실행하세요.

### 성능 최적화

- SSD 사용 권장
- 충분한 RAM 확보 (8GB 이상)
- 멀티프로세싱 고려 (대용량 데이터의 경우) 