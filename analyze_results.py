#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
실험 결과 분석 스크립트

YOLOv8 실험 결과를 분석하고 인사이트를 제공합니다.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def load_results():
    """실험 결과 로드"""
    results_path = Path("experiment_results/experiment_results.json")
    
    if not results_path.exists():
        print("❌ 실험 결과 파일을 찾을 수 없습니다.")
        print("먼저 'python yolov8_experiment.py'를 실행하세요!")
        return None
    
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    return results

def analyze_performance(results):
    """성능 분석"""
    print("📊 성능 분석")
    print("=" * 40)
    
    if not results:
        return
    
    # 성능 지표 추출
    performance_data = []
    
    for model_size, data in results.items():
        if 'evaluation' in data:
            eval_data = data['evaluation']
            performance_data.append({
                'Model': f'YOLOv8{model_size}',
                'mAP50': eval_data['mAP50'],
                'mAP50-95': eval_data['mAP50-95'],
                'Precision': eval_data['precision'],
                'Recall': eval_data['recall'],
                'Training Time (min)': data['training_time'] / 60,
                'Model Size (MB)': eval_data['model_size_mb'],
                'Batch Size': data['batch_size']
            })
    
    if not performance_data:
        print("❌ 평가 데이터가 없습니다.")
        return
    
    df = pd.DataFrame(performance_data)
    
    # 1. 정확도 비교
    print("\n🎯 정확도 비교:")
    for _, row in df.iterrows():
        print(f"   {row['Model']}: mAP50={row['mAP50']:.4f}, mAP50-95={row['mAP50-95']:.4f}")
    
    # 2. 속도 비교
    print("\n⚡ 속도 비교:")
    for _, row in df.iterrows():
        print(f"   {row['Model']}: 학습시간={row['Training Time (min)']:.1f}분")
    
    # 3. 모델 크기 비교
    print("\n📦 모델 크기 비교:")
    for _, row in df.iterrows():
        print(f"   {row['Model']}: {row['Model Size (MB)']:.1f}MB")
    
    # 4. 성능 대비 효율성 분석
    print("\n💡 효율성 분석:")
    
    if len(df) >= 2:
        # mAP50 대비 학습 시간 효율성
        df['Efficiency'] = df['mAP50'] / (df['Training Time (min)'] / 60)  # mAP50 per hour
        
        for _, row in df.iterrows():
            print(f"   {row['Model']}: 효율성={row['Efficiency']:.4f} mAP50/시간")
        
        # 최고 성능 모델
        best_map50 = df.loc[df['mAP50'].idxmax()]
        print(f"\n🏆 최고 mAP50: {best_map50['Model']} ({best_map50['mAP50']:.4f})")
        
        # 가장 빠른 모델
        fastest = df.loc[df['Training Time (min)'].idxmin()]
        print(f"⚡ 가장 빠름: {fastest['Model']} ({fastest['Training Time (min)']:.1f}분)")
        
        # 가장 효율적인 모델
        most_efficient = df.loc[df['Efficiency'].idxmax()]
        print(f"💡 가장 효율적: {most_efficient['Model']} ({most_efficient['Efficiency']:.4f} mAP50/시간)")
    
    return df

def create_detailed_visualization(df):
    """상세 시각화 생성"""
    if df is None or len(df) < 2:
        print("❌ 시각화할 데이터가 부족합니다.")
        return
    
    print("\n📈 상세 시각화 생성 중...")
    
    # 그래프 생성
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('YOLOv8 모델 상세 성능 분석', fontsize=16)
    
    models = df['Model'].tolist()
    
    # 1. mAP50 비교
    axes[0, 0].bar(models, df['mAP50'], color=['#FF6B6B', '#4ECDC4'])
    axes[0, 0].set_title('mAP50 비교')
    axes[0, 0].set_ylabel('mAP50')
    axes[0, 0].set_ylim(0, 1)
    
    # 2. mAP50-95 비교
    axes[0, 1].bar(models, df['mAP50-95'], color=['#FF6B6B', '#4ECDC4'])
    axes[0, 1].set_title('mAP50-95 비교')
    axes[0, 1].set_ylabel('mAP50-95')
    axes[0, 1].set_ylim(0, 1)
    
    # 3. Precision vs Recall
    axes[0, 2].scatter(df['Precision'], df['Recall'], s=200, c=['#FF6B6B', '#4ECDC4'])
    for i, model in enumerate(models):
        axes[0, 2].annotate(model, (df['Precision'].iloc[i], df['Recall'].iloc[i]), 
                           xytext=(5, 5), textcoords='offset points')
    axes[0, 2].set_xlabel('Precision')
    axes[0, 2].set_ylabel('Recall')
    axes[0, 2].set_title('Precision vs Recall')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 학습 시간 비교
    axes[1, 0].bar(models, df['Training Time (min)'], color=['#FF6B6B', '#4ECDC4'])
    axes[1, 0].set_title('학습 시간 비교')
    axes[1, 0].set_ylabel('시간 (분)')
    
    # 5. 모델 크기 비교
    axes[1, 1].bar(models, df['Model Size (MB)'], color=['#FF6B6B', '#4ECDC4'])
    axes[1, 1].set_title('모델 크기 비교')
    axes[1, 1].set_ylabel('크기 (MB)')
    
    # 6. 효율성 비교
    if 'Efficiency' in df.columns:
        axes[1, 2].bar(models, df['Efficiency'], color=['#FF6B6B', '#4ECDC4'])
        axes[1, 2].set_title('효율성 비교 (mAP50/시간)')
        axes[1, 2].set_ylabel('효율성')
    
    plt.tight_layout()
    
    # 그래프 저장
    output_dir = Path("experiment_results")
    plot_path = output_dir / 'detailed_analysis.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📈 상세 분석 그래프 저장: {plot_path}")
    
    plt.show()

def generate_recommendations(df):
    """권장사항 생성"""
    print("\n💡 권장사항")
    print("=" * 40)
    
    if df is None or len(df) < 2:
        return
    
    # 시나리오별 권장사항
    scenarios = {
        "실시간 추론이 필요한 경우": "가장 빠른 모델",
        "정확도가 중요한 경우": "가장 정확한 모델", 
        "리소스가 제한적인 경우": "가장 효율적인 모델",
        "균형잡힌 성능이 필요한 경우": "균형잡힌 모델"
    }
    
    for scenario, criteria in scenarios.items():
        print(f"\n🎯 {scenario}:")
        
        if criteria == "가장 빠른 모델":
            fastest = df.loc[df['Training Time (min)'].idxmin()]
            print(f"   → {fastest['Model']} (학습시간: {fastest['Training Time (min)']:.1f}분)")
        
        elif criteria == "가장 정확한 모델":
            most_accurate = df.loc[df['mAP50'].idxmax()]
            print(f"   → {most_accurate['Model']} (mAP50: {most_accurate['mAP50']:.4f})")
        
        elif criteria == "가장 효율적인 모델":
            if 'Efficiency' in df.columns:
                most_efficient = df.loc[df['Efficiency'].idxmax()]
                print(f"   → {most_efficient['Model']} (효율성: {most_efficient['Efficiency']:.4f} mAP50/시간)")
        
        elif criteria == "균형잡힌 모델":
            # mAP50과 효율성의 가중 평균
            if 'Efficiency' in df.columns:
                df['Balance'] = (df['mAP50'] * 0.7 + df['Efficiency'] * 0.3)
                most_balanced = df.loc[df['Balance'].idxmax()]
                print(f"   → {most_balanced['Model']} (균형점수: {most_balanced['Balance']:.4f})")
    
    # 일반적인 권장사항
    print(f"\n📋 일반적인 권장사항:")
    print(f"   • 모바일/엣지 디바이스: YOLOv8n")
    print(f"   • 서버/데스크톱: YOLOv8s")
    print(f"   • 정확도 우선: YOLOv8s 이상")
    print(f"   • 속도 우선: YOLOv8n")

def main():
    """메인 함수"""
    print("🔍 YOLOv8 실험 결과 분석")
    print("=" * 50)
    
    # 결과 로드
    results = load_results()
    
    if results is None:
        return
    
    # 성능 분석
    df = analyze_performance(results)
    
    # 상세 시각화
    create_detailed_visualization(df)
    
    # 권장사항 생성
    generate_recommendations(df)
    
    print("\n🎉 분석 완료!")
    print("📁 결과 확인: experiment_results/")

if __name__ == "__main__":
    main() 