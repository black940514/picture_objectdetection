#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 모델 실험 스크립트

YOLOv8, DETR, RT-DETR 모델을 순차적으로 실험하고 성능을 비교합니다.
"""

import os
import subprocess
import sys
import time
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

class ComprehensiveExperiment:
    def __init__(self):
        """통합 실험 초기화"""
        self.experiments = [
            {'name': 'YOLOv8', 'script': 'yolov8_experiment.py', 'output_dir': 'experiment_results'},
            {'name': 'DETR', 'script': 'detr_experiment.py', 'output_dir': 'detr_experiment_results'},
        ]
        
        print("🔬 통합 모델 실험 시작")
        print("=" * 50)
        print("실험할 모델들:")
        for exp in self.experiments:
            print(f"  • {exp['name']}")
    
    def check_prerequisites(self):
        """사전 조건 확인"""
        print("\n📋 사전 조건 확인 중...")
        
        # 데이터셋 확인
        if not os.path.exists("yolo_dataset/dataset.yaml"):
            print("❌ YOLO 데이터셋이 없습니다.")
            print("먼저 'python aihub_to_yolo_converter.py'를 실행하세요!")
            return False
        
        # 필요한 스크립트 확인
        for exp in self.experiments:
            if not os.path.exists(exp['script']):
                print(f"❌ {exp['script']} 파일이 없습니다.")
                return False
        
        print("✅ 모든 사전 조건 확인 완료")
        return True
    
    def run_experiment(self, experiment):
        """개별 실험 실행"""
        print(f"\n{'='*20} {experiment['name']} 실험 시작 {'='*20}")
        
        start_time = time.time()
        
        try:
            # 실험 스크립트 실행
            result = subprocess.run(
                [sys.executable, experiment['script']],
                capture_output=True,
                text=True,
                timeout=7200  # 2시간 타임아웃
            )
            
            if result.returncode == 0:
                print(f"✅ {experiment['name']} 실험 완료")
                print(f"   소요 시간: {(time.time() - start_time)/60:.1f}분")
                return True
            else:
                print(f"❌ {experiment['name']} 실험 실패")
                print(f"   에러: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print(f"❌ {experiment['name']} 실험 타임아웃 (2시간 초과)")
            return False
        except Exception as e:
            print(f"❌ {experiment['name']} 실험 중 오류: {e}")
            return False
    
    def collect_results(self):
        """모든 실험 결과 수집"""
        print("\n📊 실험 결과 수집 중...")
        
        all_results = {}
        
        for exp in self.experiments:
            results_file = Path(exp['output_dir']) / f'{exp["name"].lower()}_experiment_results.json'
            
            if results_file.exists():
                with open(results_file, 'r', encoding='utf-8') as f:
                    all_results[exp['name']] = json.load(f)
                print(f"✅ {exp['name']} 결과 로드")
            else:
                print(f"⚠️ {exp['name']} 결과 파일 없음")
        
        return all_results
    
    def create_comprehensive_comparison(self, all_results):
        """포괄적인 모델 비교"""
        print("\n📈 포괄적인 모델 비교 생성 중...")
        
        comparison_data = []
        
        # 각 모델의 결과를 통합
        for model_name, results in all_results.items():
            if model_name == 'YOLOv8':
                # YOLOv8은 n, s 모델이 있음
                for model_size, result in results.items():
                    if 'evaluation' in result:
                        eval_data = result['evaluation']
                        comparison_data.append({
                            'Model': f'YOLOv8{model_size}',
                            'Family': 'YOLO',
                            'mAP50': eval_data['mAP50'],
                            'mAP50-95': eval_data['mAP50-95'],
                            'Precision': eval_data['precision'],
                            'Recall': eval_data['recall'],
                            'Training Time (min)': result['training_time'] / 60,
                            'Model Size (MB)': eval_data['model_size_mb'],
                            'Batch Size': result['batch_size']
                        })
            else:
                # DETR, RT-DETR
                for model_type, result in results.items():
                    if 'evaluation' in result:
                        eval_data = result['evaluation']
                        comparison_data.append({
                            'Model': model_type.upper(),
                            'Family': model_name,
                            'mAP50': eval_data['mAP50'],
                            'mAP50-95': eval_data['mAP50-95'],
                            'Precision': eval_data['precision'],
                            'Recall': eval_data['recall'],
                            'Training Time (min)': result['training_time'] / 60,
                            'Model Size (MB)': eval_data['model_size_mb'],
                            'Batch Size': result['batch_size']
                        })
        
        if not comparison_data:
            print("❌ 비교할 데이터가 없습니다")
            return None
        
        # DataFrame 생성
        df = pd.DataFrame(comparison_data)
        
        # 결과 저장
        output_dir = Path("comprehensive_results")
        output_dir.mkdir(exist_ok=True)
        
        df.to_csv(output_dir / 'all_models_comparison.csv', index=False)
        print(f"💾 비교 결과 저장: {output_dir / 'all_models_comparison.csv'}")
        
        return df
    
    def create_final_visualization(self, df):
        """최종 시각화 생성"""
        if df is None or len(df) < 2:
            print("❌ 시각화할 데이터가 부족합니다")
            return
        
        print("\n📊 최종 시각화 생성 중...")
        
        # 그래프 생성
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('YOLOv8 vs DETR vs RT-DETR 종합 성능 비교', fontsize=16)
        
        models = df['Model'].tolist()
        families = df['Family'].tolist()
        
        # 색상 매핑
        family_colors = {
            'YOLO': '#FF6B6B',
            'DETR': '#4ECDC4',
            'RT-DETR': '#45B7D1'
        }
        colors = [family_colors[family] for family in families]
        
        # 수치 데이터
        map50_scores = df['mAP50'].tolist()
        map_scores = df['mAP50-95'].tolist()
        precision_scores = df['Precision'].tolist()
        recall_scores = df['Recall'].tolist()
        training_times = df['Training Time (min)'].tolist()
        model_sizes = df['Model Size (MB)'].tolist()
        
        # 1. mAP50 비교
        bars1 = axes[0, 0].bar(models, map50_scores, color=colors)
        axes[0, 0].set_title('mAP50 비교')
        axes[0, 0].set_ylabel('mAP50')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. mAP50-95 비교
        bars2 = axes[0, 1].bar(models, map_scores, color=colors)
        axes[0, 1].set_title('mAP50-95 비교')
        axes[0, 1].set_ylabel('mAP50-95')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Precision vs Recall
        scatter = axes[0, 2].scatter(precision_scores, recall_scores, s=200, c=colors)
        for i, model in enumerate(models):
            axes[0, 2].annotate(model, (precision_scores[i], recall_scores[i]), 
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[0, 2].set_xlabel('Precision')
        axes[0, 2].set_ylabel('Recall')
        axes[0, 2].set_title('Precision vs Recall')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 학습 시간 비교
        bars4 = axes[1, 0].bar(models, training_times, color=colors)
        axes[1, 0].set_title('학습 시간 비교')
        axes[1, 0].set_ylabel('시간 (분)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. 모델 크기 비교
        bars5 = axes[1, 1].bar(models, model_sizes, color=colors)
        axes[1, 1].set_title('모델 크기 비교')
        axes[1, 1].set_ylabel('크기 (MB)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. 효율성 비교
        efficiency = [map50 / (time/60) for map50, time in zip(map50_scores, training_times)]
        bars6 = axes[1, 2].bar(models, efficiency, color=colors)
        axes[1, 2].set_title('효율성 비교 (mAP50/시간)')
        axes[1, 2].set_ylabel('효율성')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        # 범례 추가
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, label=family) 
                          for family, color in family_colors.items()]
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))
        
        plt.tight_layout()
        
        # 그래프 저장
        output_dir = Path("comprehensive_results")
        plot_path = output_dir / 'final_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 최종 비교 그래프 저장: {plot_path}")
        
        plt.show()
    
    def generate_final_report(self, df):
        """최종 보고서 생성"""
        if df is None:
            return
        
        print("\n📋 최종 보고서 생성 중...")
        
        # 최고 성능 모델들
        best_map50 = df.loc[df['mAP50'].idxmax()]
        fastest = df.loc[df['Training Time (min)'].idxmin()]
        smallest = df.loc[df['Model Size (MB)'].idxmin()]
        
        # 효율성 계산
        df['Efficiency'] = df['mAP50'] / (df['Training Time (min)'] / 60)
        most_efficient = df.loc[df['Efficiency'].idxmax()]
        
        # 보고서 생성
        report = f"""
# 종합 모델 실험 보고서

## 🏆 최고 성능 모델
- **최고 mAP50**: {best_map50['Model']} ({best_map50['mAP50']:.4f})
- **가장 빠름**: {fastest['Model']} ({fastest['Training Time (min)']:.1f}분)
- **가장 작음**: {smallest['Model']} ({smallest['Model Size (MB)']:.1f}MB)
- **가장 효율적**: {most_efficient['Model']} ({most_efficient['Efficiency']:.4f} mAP50/시간)

## 📊 모델별 성능 요약
"""
        
        for family in df['Family'].unique():
            family_data = df[df['Family'] == family]
            report += f"\n### {family} 패밀리\n"
            for _, row in family_data.iterrows():
                report += f"- **{row['Model']}**: mAP50={row['mAP50']:.4f}, 시간={row['Training Time (min)']:.1f}분, 크기={row['Model Size (MB)']:.1f}MB\n"
        
        report += f"""
## 💡 권장사항

### 시나리오별 추천
- **실시간 추론**: {fastest['Model']} (가장 빠름)
- **정확도 우선**: {best_map50['Model']} (최고 성능)
- **리소스 제한**: {smallest['Model']} (가장 작음)
- **균형잡힌 성능**: {most_efficient['Model']} (가장 효율적)

### 일반적인 가이드라인
- **모바일/엣지**: YOLOv8n (빠르고 작음)
- **서버/데스크톱**: YOLOv8s 또는 DETR (정확함)
- **연구/개발**: RT-DETR (최신 기술)

## 📁 결과 파일
- 비교표: comprehensive_results/all_models_comparison.csv
- 시각화: comprehensive_results/final_comparison.png
- 상세 결과: 각 모델별 experiment_results/ 폴더
"""
        
        # 보고서 저장
        output_dir = Path("comprehensive_results")
        report_path = output_dir / 'final_report.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"📄 최종 보고서 저장: {report_path}")
        
        # 콘솔 출력
        print("\n" + "="*50)
        print("📋 최종 보고서 요약")
        print("="*50)
        print(f"🏆 최고 mAP50: {best_map50['Model']} ({best_map50['mAP50']:.4f})")
        print(f"⚡ 가장 빠름: {fastest['Model']} ({fastest['Training Time (min)']:.1f}분)")
        print(f"📦 가장 작음: {smallest['Model']} ({smallest['Model Size (MB)']:.1f}MB)")
        print(f"💡 가장 효율적: {most_efficient['Model']} ({most_efficient['Efficiency']:.4f} mAP50/시간)")
    
    def run_all_experiments(self):
        """모든 실험 실행"""
        print("🚀 통합 실험 시작")
        
        # 사전 조건 확인
        if not self.check_prerequisites():
            return
        
        # 각 실험 실행
        successful_experiments = []
        
        for exp in self.experiments:
            if self.run_experiment(exp):
                successful_experiments.append(exp)
            else:
                print(f"⚠️ {exp['name']} 실험 실패, 다음 실험으로 진행")
        
        if not successful_experiments:
            print("❌ 모든 실험이 실패했습니다")
            return
        
        # 결과 수집 및 분석
        all_results = self.collect_results()
        
        if all_results:
            # 포괄적 비교
            df = self.create_comprehensive_comparison(all_results)
            
            # 시각화
            self.create_final_visualization(df)
            
            # 최종 보고서
            self.generate_final_report(df)
        
        print("\n🎉 통합 실험 완료!")
        print("📁 결과 확인: comprehensive_results/")

def main():
    """메인 함수"""
    experiment = ComprehensiveExperiment()
    experiment.run_all_experiments()

if __name__ == "__main__":
    main() 