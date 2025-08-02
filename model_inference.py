#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
학습된 모델 추론 및 시각화

YOLOv8, DETR, RT-DETR 모델로 HTD_sample_data 이미지에 대해 추론하고 결과를 시각화합니다.
"""

import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from ultralytics import YOLO
from transformers import DetrForObjectDetection, DetrImageProcessor
from PIL import Image
import time
from datetime import datetime

class ModelInference:
    def __init__(self):
        """추론 시스템 초기화"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sample_data_path = Path("HTD_sample_data")
        self.output_dir = Path("inference_results")
        self.output_dir.mkdir(exist_ok=True)
        
        # 클래스 이름 (YOLO 데이터셋과 동일)
        self.class_names = [
            "꽃", "나무", "구름", "태양",  # 공통 클래스 (0-3)
            "집전체", "지붕", "집벽", "문", "창문", "굴뚝", "연기", "울타리", "길", "연못", "산", "잔디",  # 집 전용 클래스 (4-15)
            "나무전체", "기둥", "수관", "가지", "뿌리", "나뭇잎", "열매", "그네", "새", "다람쥐", "달", "별"  # 나무 전용 클래스 (16-27)
        ]
        
        # 색상 팔레트 (각 클래스별 고유 색상)
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3), dtype=np.uint8)
        
        print(f"🔍 모델 추론 시스템 초기화")
        print(f"📱 사용 디바이스: {self.device}")
        print(f"📁 샘플 데이터: {self.sample_data_path}")
        print(f"📁 출력 경로: {self.output_dir}")
    
    def load_models(self):
        """학습된 모델들 로드"""
        print("\n📥 학습된 모델 로드 중...")
        
        self.models = {}
        
        # YOLOv8 모델들 로드
        yolo_models = ['n', 's']
        for model_size in yolo_models:
            model_path = f"runs/train/yolov8{model_size}_experiment/weights/best.pt"
            if os.path.exists(model_path):
                try:
                    self.models[f'YOLOv8{model_size}'] = YOLO(model_path)
                    print(f"✅ YOLOv8{model_size} 로드 완료")
                except Exception as e:
                    print(f"❌ YOLOv8{model_size} 로드 실패: {e}")
            else:
                print(f"⚠️ YOLOv8{model_size} 모델 파일 없음: {model_path}")
        
        # DETR 모델 로드
        detr_model_path = "./detr_best_model"
        if os.path.exists(detr_model_path):
            try:
                self.models['DETR'] = DetrForObjectDetection.from_pretrained(detr_model_path)
                self.models['DETR_processor'] = DetrImageProcessor.from_pretrained(detr_model_path)
                self.models['DETR'].to(self.device)
                print(f"✅ DETR 로드 완료")
            except Exception as e:
                print(f"❌ DETR 로드 실패: {e}")
        else:
            print(f"⚠️ DETR 모델 파일 없음: {detr_model_path}")
        
        if not self.models:
            print("❌ 로드된 모델이 없습니다!")
            return False
        
        print(f"✅ 총 {len([k for k in self.models.keys() if not k.endswith('_processor')])}개 모델 로드 완료")
        return True
    
    def get_sample_images(self):
        """샘플 이미지 목록 가져오기"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(self.sample_data_path.glob(f"*{ext}"))
            image_files.extend(self.sample_data_path.glob(f"*{ext.upper()}"))
        
        return sorted(image_files)
    
    def inference_yolo(self, model, image_path, confidence=0.25):
        """YOLOv8 모델 추론"""
        try:
            # YOLO 추론
            results = model(image_path, conf=confidence)
            
            # 결과 파싱
            detections = []
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for box, conf, class_id in zip(boxes, confidences, class_ids):
                        detections.append({
                            'box': box.tolist(),
                            'confidence': float(conf),
                            'class_id': int(class_id),
                            'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f"Unknown_{class_id}"
                        })
            
            return detections
            
        except Exception as e:
            print(f"❌ YOLO 추론 실패: {e}")
            return []
    
    def inference_detr(self, model, processor, image_path, confidence=0.25):
        """DETR 모델 추론"""
        try:
            # 이미지 로드 및 전처리
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 추론
            with torch.no_grad():
                outputs = model(**inputs)
            
            # 결과 후처리
            target_sizes = torch.tensor([image.size[::-1]])
            results = processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=confidence
            )[0]
            
            # 결과 파싱
            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                detections.append({
                    'box': box.cpu().numpy().tolist(),
                    'confidence': float(score),
                    'class_id': int(label),
                    'class_name': self.class_names[label] if label < len(self.class_names) else f"Unknown_{label}"
                })
            
            return detections
            
        except Exception as e:
            print(f"❌ DETR 추론 실패: {e}")
            return []
    
    def visualize_detections(self, image_path, detections, model_name, save_path):
        """탐지 결과 시각화"""
        try:
            # 이미지 로드
            image = cv2.imread(str(image_path))
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 탐지 결과 그리기
            for detection in detections:
                box = detection['box']
                confidence = detection['confidence']
                class_id = detection['class_id']
                class_name = detection['class_name']
                
                # 박스 좌표
                x1, y1, x2, y2 = map(int, box)
                
                # 색상 선택
                color = self.colors[class_id % len(self.colors)]
                color_tuple = tuple(map(int, color))
                
                # 박스 그리기
                cv2.rectangle(image_rgb, (x1, y1), (x2, y2), color_tuple, 2)
                
                # 라벨 텍스트
                label = f"{class_name}: {confidence:.2f}"
                
                # 텍스트 배경 크기 계산
                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                
                # 텍스트 배경 그리기
                cv2.rectangle(image_rgb, (x1, y1 - text_height - 10), (x1 + text_width, y1), color_tuple, -1)
                
                # 텍스트 그리기
                cv2.putText(image_rgb, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # 이미지 저장
            plt.figure(figsize=(12, 8))
            plt.imshow(image_rgb)
            plt.title(f"{model_name} - {image_path.name}")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return True
            
        except Exception as e:
            print(f"❌ 시각화 실패: {e}")
            return False
    
    def run_inference_on_all_models(self):
        """모든 모델로 추론 실행"""
        print("\n🚀 모든 모델 추론 시작")
        
        # 모델 로드
        if not self.load_models():
            return
        
        # 샘플 이미지 가져오기
        sample_images = self.get_sample_images()
        if not sample_images:
            print("❌ 샘플 이미지를 찾을 수 없습니다!")
            return
        
        print(f"📸 {len(sample_images)}개 이미지 발견")
        
        # 결과 저장용
        all_results = {}
        
        # 각 모델별로 추론
        for model_name, model in self.models.items():
            if model_name.endswith('_processor'):
                continue
                
            print(f"\n🔍 {model_name} 추론 중...")
            model_results = {}
            
            # 모델별 출력 폴더 생성
            model_output_dir = self.output_dir / model_name
            model_output_dir.mkdir(exist_ok=True)
            
            for image_path in sample_images:
                print(f"   📷 {image_path.name} 처리 중...")
                
                start_time = time.time()
                
                # 모델별 추론
                if model_name.startswith('YOLOv8'):
                    detections = self.inference_yolo(model, image_path)
                elif model_name == 'DETR':
                    detections = self.inference_detr(model, self.models['DETR_processor'], image_path)
                else:
                    detections = []
                
                inference_time = time.time() - start_time
                
                # 결과 저장
                result_info = {
                    'detections': detections,
                    'inference_time': inference_time,
                    'num_detections': len(detections)
                }
                model_results[image_path.name] = result_info
                
                # 시각화
                save_path = model_output_dir / f"{image_path.stem}_result.png"
                self.visualize_detections(image_path, detections, model_name, save_path)
                
                print(f"     ✅ {len(detections)}개 객체 탐지, {inference_time:.3f}초")
            
            all_results[model_name] = model_results
        
        # 종합 결과 저장
        self.save_comprehensive_results(all_results, sample_images)
        
        print(f"\n🎉 모든 추론 완료!")
        print(f"📁 결과 확인: {self.output_dir}")
    
    def save_comprehensive_results(self, all_results, sample_images):
        """종합 결과 저장"""
        print("\n💾 종합 결과 저장 중...")
        
        # JSON 결과 저장
        results_file = self.output_dir / "inference_results.json"
        
        # JSON 직렬화 가능한 형태로 변환
        serializable_results = {}
        for model_name, model_results in all_results.items():
            serializable_results[model_name] = {}
            for image_name, result in model_results.items():
                serializable_results[model_name][image_name] = {
                    'detections': result['detections'],
                    'inference_time': result['inference_time'],
                    'num_detections': result['num_detections']
                }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        # 요약 보고서 생성
        self.generate_summary_report(all_results, sample_images)
        
        print(f"✅ 결과 저장: {results_file}")
    
    def generate_summary_report(self, all_results, sample_images):
        """요약 보고서 생성"""
        print("\n📋 요약 보고서 생성 중...")
        
        report = f"""# 모델 추론 결과 요약 보고서

생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
테스트 이미지 수: {len(sample_images)}

## 📊 모델별 성능 요약

"""
        
        for model_name, model_results in all_results.items():
            total_detections = sum(result['num_detections'] for result in model_results.values())
            avg_inference_time = np.mean([result['inference_time'] for result in model_results.values()])
            total_inference_time = sum(result['inference_time'] for result in model_results.values())
            
            report += f"""
### {model_name}
- **총 탐지 객체 수**: {total_detections}개
- **평균 추론 시간**: {avg_inference_time:.3f}초
- **총 추론 시간**: {total_inference_time:.3f}초
- **이미지당 평균 탐지**: {total_detections/len(sample_images):.1f}개

"""
        
        # 이미지별 상세 결과
        report += "\n## 📸 이미지별 상세 결과\n\n"
        
        for image_name in sample_images:
            report += f"### {image_name.name}\n"
            for model_name, model_results in all_results.items():
                if image_name.name in model_results:
                    result = model_results[image_name.name]
                    report += f"- **{model_name}**: {result['num_detections']}개 탐지, {result['inference_time']:.3f}초\n"
            report += "\n"
        
        # 파일 저장
        report_file = self.output_dir / "inference_summary_report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"📄 요약 보고서 저장: {report_file}")
        
        # 콘솔 출력
        print("\n" + "="*50)
        print("📊 추론 결과 요약")
        print("="*50)
        for model_name, model_results in all_results.items():
            total_detections = sum(result['num_detections'] for result in model_results.values())
            avg_time = np.mean([result['inference_time'] for result in model_results.values()])
            print(f"{model_name}: {total_detections}개 탐지, 평균 {avg_time:.3f}초")

def main():
    """메인 함수"""
    print("🔍 학습된 모델 추론 및 시각화")
    print("=" * 50)
    
    # 추론 시스템 초기화
    inference_system = ModelInference()
    
    # 추론 실행
    inference_system.run_inference_on_all_models()

if __name__ == "__main__":
    main() 