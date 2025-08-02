#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 간단한 파인튜닝 학습 스크립트 (주니어 수준)

CUDA GPU를 사용하여 아동 미술심리 진단 데이터셋으로 YOLOv8 모델을 학습합니다.
"""

import os
import torch
from ultralytics import YOLO
from pathlib import Path

def check_gpu():
    """GPU 사용 가능 여부 확인"""
    print("=== GPU 정보 확인 ===")
    
    if torch.cuda.is_available():
        print(f"✅ CUDA 사용 가능!")
        print(f"GPU 개수: {torch.cuda.device_count()}")
        print(f"현재 GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return True
    else:
        print("❌ CUDA 사용 불가능 - CPU 사용")
        return False

def train_yolo():
    """YOLOv8 모델 학습"""
    print("\n=== YOLOv8 학습 시작 ===")
    
    # 1. GPU 확인
    use_gpu = check_gpu()
    
    # 2. 데이터셋 경로 확인
    dataset_path = "yolo_dataset/dataset.yaml"
    if not os.path.exists(dataset_path):
        print(f"❌ 데이터셋 파일을 찾을 수 없습니다: {dataset_path}")
        print("먼저 'python aihub_to_yolo_converter.py'를 실행하세요!")
        return
    
    print(f"✅ 데이터셋 파일 확인: {dataset_path}")
    
    # 3. YOLOv8 모델 로드
    print("\n📥 YOLOv8 모델 로드 중...")
    try:
        # YOLOv8n (가장 작고 빠른 모델)
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8n 모델 로드 완료!")
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        return
    
    # 4. 학습 설정
    print("\n⚙️ 학습 설정:")
    
    # GPU 사용 설정
    device = 0 if use_gpu else 'cpu'
    print(f"   디바이스: {device}")
    
    # 기본 학습 설정 (주니어 수준)
    training_config = {
        'data': dataset_path,        # 데이터셋 경로
        'epochs': 50,                # 학습 에포크 (적당한 수준)
        'batch': 8,                  # 배치 크기 (GPU 메모리에 맞춤)
        'imgsz': 640,                # 이미지 크기
        'device': device,            # GPU 사용
        'workers': 4,                # 데이터 로더 워커 수
        'project': 'runs/train',     # 결과 저장 폴더
        'name': 'yolov8n_simple',    # 실험 이름
        'patience': 20,              # Early stopping (20 에포크 동안 개선 없으면 중단)
        'save': True,                # 모델 저장
        'plots': True,               # 그래프 생성
        'verbose': True,             # 상세 출력
    }
    
    print(f"   에포크: {training_config['epochs']}")
    print(f"   배치 크기: {training_config['batch']}")
    print(f"   이미지 크기: {training_config['imgsz']}")
    print(f"   Early stopping patience: {training_config['patience']}")
    
    # 5. 학습 실행
    print("\n🚀 학습 시작!")
    print("학습 중... (시간이 오래 걸릴 수 있습니다)")
    
    try:
        # 학습 실행
        results = model.train(**training_config)
        
        print("\n✅ 학습 완료!")
        
        # 6. 결과 출력
        print("\n📊 학습 결과:")
        if hasattr(results, 'results_dict'):
            best_map = results.results_dict.get('metrics/mAP50(B)', 'N/A')
            print(f"   최고 mAP50: {best_map}")
        
        # 7. 모델 경로 출력
        best_model_path = f"runs/train/yolov8n_simple/weights/best.pt"
        if os.path.exists(best_model_path):
            print(f"   최고 모델 저장: {best_model_path}")
        
        return results
        
    except Exception as e:
        print(f"❌ 학습 중 오류 발생: {e}")
        return None

def test_model():
    """학습된 모델 테스트"""
    print("\n=== 모델 테스트 ===")
    
    model_path = "runs/train/yolov8n_simple/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ 학습된 모델을 찾을 수 없습니다: {model_path}")
        return
    
    print(f"📥 모델 로드: {model_path}")
    
    try:
        # 모델 로드
        model = YOLO(model_path)
        
        # 검증 데이터로 테스트
        dataset_path = "yolo_dataset/dataset.yaml"
        results = model.val(data=dataset_path)
        
        print("✅ 모델 테스트 완료!")
        print(f"   mAP50: {results.box.map50:.4f}")
        print(f"   mAP50-95: {results.box.map:.4f}")
        
    except Exception as e:
        print(f"❌ 모델 테스트 실패: {e}")

def main():
    """메인 함수"""
    print("🎯 YOLOv8 간단한 파인튜닝 학습")
    print("=" * 50)
    
    # 1. 학습 실행
    results = train_yolo()
    
    if results:
        # 2. 모델 테스트
        test_model()
        
        print("\n🎉 모든 작업 완료!")
        print("\n📁 결과 확인:")
        print("   - 학습 결과: runs/train/yolov8n_simple/")
        print("   - 최고 모델: runs/train/yolov8n_simple/weights/best.pt")
        print("   - 그래프: runs/train/yolov8n_simple/results.png")
    else:
        print("\n❌ 학습 실패!")

if __name__ == "__main__":
    main() 