#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
추론 결과 비교 및 시각화

여러 모델의 추론 결과를 비교하고 시각화합니다.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
from datetime import datetime

class InferenceComparison:
    def __init__(self):
        """비교 시스템 초기화"""
        self.results_file = Path("inference_results/inference_results.json")
        self.output_dir = Path("inference_comparison")
        self.output_dir.mkdir(exist_ok=True)
        
        print("📊 추론 결과 비교 시스템")
        print(f"📁 결과 파일: {self.results_file}")
        print(f"📁 출력 경로: {self.output_dir}")
    
    def load_results(self):
        """추론 결과 로드"""
        if not self.results_file.exists():
            print(f"❌ 결과 파일을 찾을 수 없습니다: {self.results_file}")
            print("먼저 'python model_inference.py'를 실행하세요!")
            return None
        
        with open(self.results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        print(f"✅ 결과 로드 완료: {len(results)}개 모델")
        return results
    
    def create_performance_comparison(self, results):
        """성능 비교 시각화"""
        print("\n📈 성능 비교 시각화 생성 중...")
        
        # 데이터 준비
        performance_data = []
        
        for model_name, model_results in results.items():
            for image_name, result in model_results.items():
                performance_data.append({
                    'Model': model_name,
                    'Image': image_name,
                    'Detections': result['num_detections'],
                    'Inference_Time': result['inference_time'],
                    'Detections_per_Second': result['num_detections'] / result['inference_time'] if result['inference_time'] > 0 else 0
                })
        
        df = pd.DataFrame(performance_data)
        
        # 그래프 생성
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('모델별 추론 성능 비교', fontsize=16)
        
        # 1. 평균 탐지 수 비교
        avg_detections = df.groupby('Model')['Detections'].mean()
        axes[0, 0].bar(avg_detections.index, avg_detections.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0, 0].set_title('평균 탐지 수')
        axes[0, 0].set_ylabel('탐지 수')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. 평균 추론 시간 비교
        avg_time = df.groupby('Model')['Inference_Time'].mean()
        axes[0, 1].bar(avg_time.index, avg_time.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0, 1].set_title('평균 추론 시간')
        axes[0, 1].set_ylabel('시간 (초)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. 초당 탐지 수 비교
        avg_dps = df.groupby('Model')['Detections_per_Second'].mean()
        axes[0, 2].bar(avg_dps.index, avg_dps.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0, 2].set_title('초당 탐지 수')
        axes[0, 2].set_ylabel('탐지/초')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. 이미지별 탐지 수 비교 (히트맵)
        pivot_detections = df.pivot(index='Image', columns='Model', values='Detections')
        sns.heatmap(pivot_detections, annot=True, cmap='YlOrRd', ax=axes[1, 0])
        axes[1, 0].set_title('이미지별 탐지 수')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. 이미지별 추론 시간 비교 (히트맵)
        pivot_time = df.pivot(index='Image', columns='Model', values='Inference_Time')
        sns.heatmap(pivot_time, annot=True, cmap='Blues', ax=axes[1, 1])
        axes[1, 1].set_title('이미지별 추론 시간')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. 탐지 수 vs 추론 시간 산점도
        for model in df['Model'].unique():
            model_data = df[df['Model'] == model]
            axes[1, 2].scatter(model_data['Inference_Time'], model_data['Detections'], 
                             label=model, alpha=0.7, s=100)
        axes[1, 2].set_xlabel('추론 시간 (초)')
        axes[1, 2].set_ylabel('탐지 수')
        axes[1, 2].set_title('탐지 수 vs 추론 시간')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 그래프 저장
        plot_path = self.output_dir / 'performance_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 성능 비교 그래프 저장: {plot_path}")
        
        plt.show()
        
        return df
    
    def create_detection_analysis(self, results):
        """탐지 결과 상세 분석"""
        print("\n🔍 탐지 결과 상세 분석 중...")
        
        # 클래스별 탐지 통계
        class_detections = {}
        
        for model_name, model_results in results.items():
            class_detections[model_name] = {}
            
            for image_name, result in model_results.items():
                for detection in result['detections']:
                    class_name = detection['class_name']
                    confidence = detection['confidence']
                    
                    if class_name not in class_detections[model_name]:
                        class_detections[model_name][class_name] = {
                            'count': 0,
                            'confidences': []
                        }
                    
                    class_detections[model_name][class_name]['count'] += 1
                    class_detections[model_name][class_name]['confidences'].append(confidence)
        
        # 클래스별 탐지 수 비교 그래프
        all_classes = set()
        for model_data in class_detections.values():
            all_classes.update(model_data.keys())
        
        all_classes = sorted(list(all_classes))
        
        # 데이터 준비
        class_comparison_data = []
        for class_name in all_classes:
            for model_name in class_detections.keys():
                count = class_detections[model_name].get(class_name, {}).get('count', 0)
                class_comparison_data.append({
                    'Class': class_name,
                    'Model': model_name,
                    'Count': count
                })
        
        class_df = pd.DataFrame(class_comparison_data)
        
        # 클래스별 탐지 수 비교
        plt.figure(figsize=(15, 8))
        pivot_class = class_df.pivot(index='Class', columns='Model', values='Count')
        pivot_class = pivot_class.fillna(0)
        
        pivot_class.plot(kind='bar', figsize=(15, 8))
        plt.title('클래스별 탐지 수 비교')
        plt.xlabel('클래스')
        plt.ylabel('탐지 수')
        plt.legend(title='모델')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # 그래프 저장
        class_plot_path = self.output_dir / 'class_detection_comparison.png'
        plt.savefig(class_plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 클래스별 탐지 비교 그래프 저장: {class_plot_path}")
        
        plt.show()
        
        return class_detections
    
    def generate_comparison_report(self, results, performance_df, class_detections):
        """비교 보고서 생성"""
        print("\n📋 비교 보고서 생성 중...")
        
        # 최고 성능 모델들
        best_detections = performance_df.groupby('Model')['Detections'].mean().idxmax()
        fastest = performance_df.groupby('Model')['Inference_Time'].mean().idxmin()
        most_efficient = performance_df.groupby('Model')['Detections_per_Second'].mean().idxmax()
        
        # 가장 많이 탐지된 클래스
        most_detected_classes = {}
        for model_name, model_data in class_detections.items():
            if model_data:
                most_detected = max(model_data.items(), key=lambda x: x[1]['count'])
                most_detected_classes[model_name] = most_detected
        
        report = f"""# 추론 결과 비교 보고서

생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 🏆 성능 최고 모델

- **가장 많은 탐지**: {best_detections}
- **가장 빠른 추론**: {fastest}
- **가장 효율적**: {most_efficient}

## 📊 모델별 성능 요약

"""
        
        for model_name in results.keys():
            model_data = performance_df[performance_df['Model'] == model_name]
            avg_detections = model_data['Detections'].mean()
            avg_time = model_data['Inference_Time'].mean()
            avg_dps = model_data['Detections_per_Second'].mean()
            
            report += f"""
### {model_name}
- **평균 탐지 수**: {avg_detections:.1f}개
- **평균 추론 시간**: {avg_time:.3f}초
- **초당 탐지 수**: {avg_dps:.1f}개
"""
            
            if model_name in most_detected_classes:
                class_name, class_data = most_detected_classes[model_name]
                avg_conf = np.mean(class_data['confidences'])
                report += f"- **가장 많이 탐지한 클래스**: {class_name} ({class_data['count']}회, 평균 신뢰도: {avg_conf:.3f})\n"
            
            report += "\n"
        
        # 이미지별 상세 분석
        report += "\n## 📸 이미지별 상세 분석\n\n"
        
        images = list(next(iter(results.values())).keys())
        for image_name in images:
            report += f"### {image_name}\n"
            for model_name in results.keys():
                if image_name in results[model_name]:
                    result = results[model_name][image_name]
                    report += f"- **{model_name}**: {result['num_detections']}개 탐지, {result['inference_time']:.3f}초\n"
            report += "\n"
        
        # 권장사항
        report += f"""
## 💡 권장사항

### 사용 시나리오별 추천
- **탐지 정확도 우선**: {best_detections} (가장 많은 객체 탐지)
- **실시간 처리**: {fastest} (가장 빠른 추론)
- **효율성 우선**: {most_efficient} (초당 가장 많은 탐지)

### 일반적인 가이드라인
- **모바일/엣지**: YOLOv8n (빠르고 효율적)
- **서버/데스크톱**: YOLOv8s (정확도와 속도 균형)
- **연구/개발**: DETR (Transformer 기반 최신 기술)
"""
        
        # 파일 저장
        report_file = self.output_dir / 'comparison_report.md'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"📄 비교 보고서 저장: {report_file}")
        
        # 콘솔 출력
        print("\n" + "="*50)
        print("📊 비교 결과 요약")
        print("="*50)
        print(f"🏆 가장 많은 탐지: {best_detections}")
        print(f"⚡ 가장 빠름: {fastest}")
        print(f"💡 가장 효율적: {most_efficient}")
    
    def run_comparison(self):
        """전체 비교 실행"""
        print("🔍 추론 결과 비교 시작")
        print("=" * 50)
        
        # 결과 로드
        results = self.load_results()
        if results is None:
            return
        
        # 성능 비교
        performance_df = self.create_performance_comparison(results)
        
        # 탐지 결과 분석
        class_detections = self.create_detection_analysis(results)
        
        # 비교 보고서 생성
        self.generate_comparison_report(results, performance_df, class_detections)
        
        print("\n🎉 비교 분석 완료!")
        print(f"📁 결과 확인: {self.output_dir}")

def main():
    """메인 함수"""
    comparison = InferenceComparison()
    comparison.run_comparison()

if __name__ == "__main__":
    main() 