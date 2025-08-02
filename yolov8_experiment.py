#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 모델 실험 및 성능 비교 (n vs s)

YOLOv8n과 YOLOv8s 모델을 학습하고 성능을 비교 분석합니다.
"""

import os
import torch
import time
import json
from ultralytics import YOLO
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

class YOLOv8Experiment:
    def __init__(self):
        """실험 초기화"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dataset_path = "yolo_dataset/dataset.yaml"
        self.results = {}
        
        print("🔬 YOLOv8 모델 실험 시작")
        print(f"📱 사용 디바이스: {self.device}")
        
        # 결과 저장 폴더 생성
        self.output_dir = Path("experiment_results")
        self.output_dir.mkdir(exist_ok=True)
    
    def check_requirements(self):
        """필요 조건 확인"""
        print("\n📋 필요 조건 확인 중...")
        
        # 데이터셋 확인
        if not os.path.exists(self.dataset_path):
            print(f"❌ 데이터셋 파일 없음: {self.dataset_path}")
            print("먼저 'python aihub_to_yolo_converter.py'를 실행하세요!")
            return False
        
        # GPU 확인
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✅ GPU: {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            print("⚠️ GPU 없음 - CPU 사용 (느림)")
        
        print("✅ 모든 조건 확인 완료")
        return True
    
    def train_model(self, model_size: str, epochs: int = 50):
        """
        모델 학습
        
        Args:
            model_size: 모델 크기 ('n' 또는 's')
            epochs: 학습 에포크 수
        """
        print(f"\n🚀 YOLOv8{model_size} 모델 학습 시작")
        
        # 모델 로드
        model_name = f'yolov8{model_size}.pt'
        print(f"📥 모델 로드: {model_name}")
        
        try:
            model = YOLO(model_name)
        except Exception as e:
            print(f"❌ 모델 로드 실패: {e}")
            return None
        
        # 학습 설정
        training_config = {
            'data': self.dataset_path,
            'epochs': epochs,
            'batch': 8 if model_size == 'n' else 4,  # s 모델은 더 큰 메모리 사용
            'imgsz': 640,
            'device': self.device,
            'workers': 4,
            'project': 'runs/train',
            'name': f'yolov8{model_size}_experiment',
            'patience': 20,
            'save': True,
            'plots': True,
            'verbose': False,  # 출력 줄이기
        }
        
        print(f"⚙️ 학습 설정:")
        print(f"   에포크: {epochs}")
        print(f"   배치 크기: {training_config['batch']}")
        print(f"   Early stopping: {training_config['patience']}")
        
        # 학습 시간 측정
        start_time = time.time()
        
        try:
            # 학습 실행
            results = model.train(**training_config)
            training_time = time.time() - start_time
            
            print(f"✅ 학습 완료! (소요 시간: {training_time/60:.1f}분)")
            
            # 결과 저장
            model_results = {
                'model_size': model_size,
                'training_time': training_time,
                'epochs': epochs,
                'batch_size': training_config['batch'],
                'results': results.results_dict if hasattr(results, 'results_dict') else {}
            }
            
            self.results[model_size] = model_results
            return results
            
        except Exception as e:
            print(f"❌ 학습 실패: {e}")
            return None
    
    def evaluate_model(self, model_size: str):
        """
        모델 평가
        
        Args:
            model_size: 모델 크기 ('n' 또는 's')
        """
        print(f"\n📊 YOLOv8{model_size} 모델 평가")
        
        model_path = f"runs/train/yolov8{model_size}_experiment/weights/best.pt"
        
        if not os.path.exists(model_path):
            print(f"❌ 모델 파일 없음: {model_path}")
            return None
        
        try:
            # 모델 로드
            model = YOLO(model_path)
            
            # 평가 실행
            start_time = time.time()
            val_results = model.val(data=self.dataset_path)
            eval_time = time.time() - start_time
            
            print(f"✅ 평가 완료! (소요 시간: {eval_time:.1f}초)")
            
            # 평가 결과 저장
            eval_results = {
                'mAP50': val_results.box.map50,
                'mAP50-95': val_results.box.map,
                'precision': val_results.box.mp,
                'recall': val_results.box.mr,
                'eval_time': eval_time
            }
            
            # 모델 크기 확인
            model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
            eval_results['model_size_mb'] = model_size_mb
            
            print(f"   mAP50: {eval_results['mAP50']:.4f}")
            print(f"   mAP50-95: {eval_results['mAP50-95']:.4f}")
            print(f"   Precision: {eval_results['precision']:.4f}")
            print(f"   Recall: {eval_results['recall']:.4f}")
            print(f"   모델 크기: {model_size_mb:.1f}MB")
            
            # 결과에 평가 정보 추가
            if model_size in self.results:
                self.results[model_size]['evaluation'] = eval_results
            
            return eval_results
            
        except Exception as e:
            print(f"❌ 평가 실패: {e}")
            return None
    
    def compare_models(self):
        """모델 성능 비교"""
        print("\n📈 모델 성능 비교")
        
        if len(self.results) < 2:
            print("❌ 비교할 모델이 부족합니다")
            return
        
        # 비교 테이블 생성
        comparison_data = []
        
        for model_size, result in self.results.items():
            if 'evaluation' in result:
                eval_data = result['evaluation']
                comparison_data.append({
                    'Model': f'YOLOv8{model_size}',
                    'mAP50': f"{eval_data['mAP50']:.4f}",
                    'mAP50-95': f"{eval_data['mAP50-95']:.4f}",
                    'Precision': f"{eval_data['precision']:.4f}",
                    'Recall': f"{eval_data['recall']:.4f}",
                    'Training Time (min)': f"{result['training_time']/60:.1f}",
                    'Model Size (MB)': f"{eval_data['model_size_mb']:.1f}",
                    'Batch Size': result['batch_size']
                })
        
        # DataFrame으로 변환
        df = pd.DataFrame(comparison_data)
        print("\n📊 성능 비교표:")
        print(df.to_string(index=False))
        
        # 결과 저장
        df.to_csv(self.output_dir / 'model_comparison.csv', index=False)
        print(f"\n💾 비교 결과 저장: {self.output_dir / 'model_comparison.csv'}")
        
        return df
    
    def create_visualization(self):
        """시각화 생성"""
        print("\n📊 시각화 생성 중...")
        
        if len(self.results) < 2:
            print("❌ 시각화할 데이터가 부족합니다")
            return
        
        # 그래프 생성
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('YOLOv8 모델 성능 비교', fontsize=16)
        
        # 데이터 준비
        models = []
        map50_scores = []
        map_scores = []
        training_times = []
        model_sizes = []
        
        for model_size, result in self.results.items():
            if 'evaluation' in result:
                models.append(f'YOLOv8{model_size}')
                map50_scores.append(result['evaluation']['mAP50'])
                map_scores.append(result['evaluation']['mAP50-95'])
                training_times.append(result['training_time'] / 60)
                model_sizes.append(result['evaluation']['model_size_mb'])
        
        # 1. mAP50 비교
        axes[0, 0].bar(models, map50_scores, color=['#FF6B6B', '#4ECDC4'])
        axes[0, 0].set_title('mAP50 비교')
        axes[0, 0].set_ylabel('mAP50')
        axes[0, 0].set_ylim(0, 1)
        
        # 2. mAP50-95 비교
        axes[0, 1].bar(models, map_scores, color=['#FF6B6B', '#4ECDC4'])
        axes[0, 1].set_title('mAP50-95 비교')
        axes[0, 1].set_ylabel('mAP50-95')
        axes[0, 1].set_ylim(0, 1)
        
        # 3. 학습 시간 비교
        axes[1, 0].bar(models, training_times, color=['#FF6B6B', '#4ECDC4'])
        axes[1, 0].set_title('학습 시간 비교')
        axes[1, 0].set_ylabel('시간 (분)')
        
        # 4. 모델 크기 비교
        axes[1, 1].bar(models, model_sizes, color=['#FF6B6B', '#4ECDC4'])
        axes[1, 1].set_title('모델 크기 비교')
        axes[1, 1].set_ylabel('크기 (MB)')
        
        plt.tight_layout()
        
        # 그래프 저장
        plot_path = self.output_dir / 'model_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 그래프 저장: {plot_path}")
        
        plt.show()
    
    def save_results(self):
        """결과 저장"""
        print("\n💾 실험 결과 저장 중...")
        
        # JSON 형태로 저장
        results_path = self.output_dir / 'experiment_results.json'
        
        # datetime 객체를 문자열로 변환
        serializable_results = {}
        for model_size, result in self.results.items():
            serializable_results[model_size] = result.copy()
            # results_dict가 있으면 제거 (직렬화 불가)
            if 'results' in serializable_results[model_size]:
                del serializable_results[model_size]['results']
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 결과 저장: {results_path}")
    
    def run_experiment(self, epochs: int = 50):
        """전체 실험 실행"""
        print("🔬 YOLOv8 모델 실험 시작")
        print("=" * 50)
        
        # 필요 조건 확인
        if not self.check_requirements():
            return
        
        # 모델별 학습 및 평가
        for model_size in ['n', 's']:
            print(f"\n{'='*20} YOLOv8{model_size} 실험 {'='*20}")
            
            # 학습
            train_results = self.train_model(model_size, epochs)
            if train_results is None:
                continue
            
            # 평가
            eval_results = self.evaluate_model(model_size)
            if eval_results is None:
                continue
        
        # 결과 비교
        if len(self.results) >= 2:
            self.compare_models()
            self.create_visualization()
        
        # 결과 저장
        self.save_results()
        
        print("\n🎉 실험 완료!")
        print(f"📁 결과 확인: {self.output_dir}")

def main():
    """메인 함수"""
    # 실험 실행
    experiment = YOLOv8Experiment()
    experiment.run_experiment(epochs=50)  # 50 에포크로 실험

if __name__ == "__main__":
    main() 