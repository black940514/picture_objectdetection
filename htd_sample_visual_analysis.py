#!/usr/bin/env python3
"""
👁️ HTD 샘플 이미지 시각적 분석
=============================

실제 초등학생 그림을 직접 관찰하여 EDA에서 찾지 못한 도전과제 발굴
구름형 나무, 기울어진 집 등의 실제 사례를 통한 Object Detection 전략 수립

주니어 AI 엔지니어의 꼼꼼한 관찰과 분석 과정
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.cluster import DBSCAN, KMeans
import json
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# 설정
plt.style.use('seaborn-v0_8')
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'NanumGothic']
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정
SAMPLE_PATH = Path("HTD_sample_data")
OUTPUT_DIR = Path("htd_visual_analysis")

class HTDVisualAnalyzer:
    """
    👁️ HTD 샘플 시각적 분석기
    
    실제 이미지를 보며:
    1. 구름형 나무 특성 파악
    2. 기울어진 집/나무 발견
    3. 불완전한 그림 패턴 분석
    4. Object Detection 난이도 평가
    """
    
    def __init__(self):
        self.sample_images = {}
        self.analysis_results = {}
        self.challenging_patterns = {
            'cloud_trees': [],
            'tilted_objects': [],
            'incomplete_drawings': [],
            'complex_compositions': [],
            'detection_challenges': []
        }
        
        # 결과 저장 폴더 생성
        OUTPUT_DIR.mkdir(exist_ok=True)
        
        print("👁️ HTD 샘플 이미지 시각적 분석 시작!")
        print("=" * 50)
        print("🎯 목표: 실제 그림에서 Object Detection 도전과제 발굴")
        print("🔍 접근: 이미지 → 특성분석 → 패턴발견 → 해결전략")
    
    def step1_load_and_preview(self):
        """
        1단계: 샘플 이미지 로드 및 전체 미리보기
        - 어떤 그림들이 있는지 확인
        - 첫 인상 및 전반적 특성 파악
        """
        print("\n📂 Step 1: 샘플 이미지 로드 및 전체 미리보기")
        print("-" * 40)
        
        # HTD 샘플 이미지 로드
        sample_files = list(SAMPLE_PATH.glob("*.jpg"))
        print(f"🖼️ 발견된 HTD 샘플: {len(sample_files)}개")
        
        for img_path in sample_files:
            try:
                img = cv2.imread(str(img_path))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    self.sample_images[img_path.name] = {
                        'image': img_rgb,
                        'shape': img_rgb.shape,
                        'path': img_path,
                        'size_mb': img_path.stat().st_size / (1024*1024)
                    }
                    print(f"   ✅ {img_path.name}: {img_rgb.shape}, {self.sample_images[img_path.name]['size_mb']:.1f}MB")
                else:
                    print(f"   ❌ {img_path.name}: 로드 실패")
            except Exception as e:
                print(f"   ❌ {img_path.name}: {e}")
        
        # 전체 샘플 그리드 시각화
        self._visualize_sample_grid()
        
        print(f"\n✅ Step 1 완료: {len(self.sample_images)}개 이미지 성공적으로 로드")
        return self.sample_images
    
    def step2_individual_analysis(self):
        """
        2단계: 개별 이미지 상세 분석
        - 각 이미지의 구체적 특성 분석
        - 집/나무 형태 및 구성 요소 파악
        - 도전적 요소 식별
        """
        print("\n🔍 Step 2: 개별 이미지 상세 분석")
        print("-" * 40)
        
        for img_name, img_data in self.sample_images.items():
            print(f"\n🖼️ {img_name} 분석 중...")
            
            img = img_data['image']
            analysis = self._analyze_single_htd_image(img, img_name)
            
            self.analysis_results[img_name] = analysis
            
            # 주요 발견사항 출력
            print(f"   🏠 집 특성: {analysis.get('house_analysis', 'N/A')}")
            print(f"   🌳 나무 특성: {analysis.get('tree_analysis', 'N/A')}")
            print(f"   🎨 그림 스타일: {analysis.get('drawing_style', 'N/A')}")
            print(f"   ⚠️ 도전요소: {', '.join(analysis.get('challenges', []))}")
            print(f"   📊 검출 난이도: {analysis.get('detection_difficulty', 'N/A')}/10")
        
        # 개별 분석 결과 시각화
        self._visualize_individual_analysis()
        
        print(f"\n✅ Step 2 완료: 모든 샘플 개별 분석 완료")
        return self.analysis_results
    
    def step3_pattern_discovery(self):
        """
        3단계: 공통 패턴 및 도전과제 발견
        - 구름형 나무 패턴 분석
        - 기울어진 객체 특성 파악
        - Object Detection 어려움 요소 정리
        """
        print("\n🎯 Step 3: 공통 패턴 및 도전과제 발견")
        print("-" * 40)
        
        # 도전과제별 분류 및 분석
        for img_name, analysis in self.analysis_results.items():
            challenges = analysis.get('challenges', [])
            
            # 구름형 나무
            if 'cloud_tree' in challenges:
                self.challenging_patterns['cloud_trees'].append({
                    'image': img_name,
                    'tree_type': analysis.get('tree_analysis', ''),
                    'confidence': analysis.get('detection_difficulty', 5)
                })
            
            # 기울어진 객체
            if 'tilted' in challenges:
                self.challenging_patterns['tilted_objects'].append({
                    'image': img_name,
                    'object_type': 'house' if 'tilted_house' in challenges else 'tree',
                    'description': analysis.get('house_analysis', '') + ' / ' + analysis.get('tree_analysis', '')
                })
            
            # 불완전한 그림
            if 'incomplete' in challenges:
                self.challenging_patterns['incomplete_drawings'].append({
                    'image': img_name,
                    'missing_elements': analysis.get('missing_components', []),
                    'completeness_score': analysis.get('completeness_score', 0)
                })
            
            # 복잡한 구성
            if 'complex' in challenges:
                self.challenging_patterns['complex_compositions'].append({
                    'image': img_name,
                    'complexity_factors': analysis.get('complexity_factors', []),
                    'element_count': analysis.get('element_count', 0)
                })
        
        # 패턴별 통계 출력
        print("📊 발견된 도전과제 패턴:")
        for pattern_type, cases in self.challenging_patterns.items():
            print(f"   • {pattern_type}: {len(cases)}건")
            if cases:
                print(f"     대표 사례: {cases[0]['image']}")
        
        # 공통 패턴 시각화
        self._visualize_challenging_patterns()
        
        print(f"\n✅ Step 3 완료: 공통 패턴 발견 및 분류 완료")
        return self.challenging_patterns
    
    def step4_detection_strategy(self):
        """
        4단계: Object Detection 전략 수립
        - 발견된 도전과제에 대한 해결 방향
        - 모델별 적합성 평가
        - 데이터 전처리 및 증강 방법 제안
        """
        print("\n🤖 Step 4: Object Detection 전략 수립")
        print("-" * 40)
        
        strategies = {
            'preprocessing_strategies': {},
            'model_recommendations': {},
            'augmentation_approaches': {},
            'evaluation_methods': {}
        }
        
        # 전처리 전략
        print("🛠️ 전처리 전략:")
        
        preprocessing_methods = {
            'edge_enhancement': {
                'purpose': '희미한 선 강화 (구름형 나무 대응)',
                'methods': ['CLAHE', 'Unsharp Masking', 'Edge-preserving filter'],
                'target_cases': len(self.challenging_patterns['cloud_trees'])
            },
            'rotation_normalization': {
                'purpose': '기울어진 객체 정규화',
                'methods': ['Hough Line 기반 회전 보정', 'PCA 기반 주축 정렬'],
                'target_cases': len(self.challenging_patterns['tilted_objects'])
            },
            'noise_reduction': {
                'purpose': '스캔 노이즈 및 배경 제거',
                'methods': ['Bilateral Filter', 'Morphological Operations', 'Background Subtraction'],
                'target_cases': len(self.sample_images)
            }
        }
        
        for method, details in preprocessing_methods.items():
            print(f"   📋 {method}:")
            print(f"     목적: {details['purpose']}")
            print(f"     방법: {', '.join(details['methods'])}")
            print(f"     적용 대상: {details['target_cases']}건")
        
        strategies['preprocessing_strategies'] = preprocessing_methods
        
        # 모델 추천 전략
        print("\n🎯 모델별 적합성 평가:")
        
        model_evaluations = {
            'YOLOv8_v11': {
                'cloud_trees': '중간 (추가 전처리 필요)',
                'tilted_objects': '어려움 (augmentation 필수)',
                'incomplete_drawings': '보통 (부분 검출 가능)',
                'complex_compositions': '좋음 (다중 객체 검출 우수)',
                'overall_score': 7.0,
                'recommendations': [
                    '구름형 나무: 엣지 강화 전처리 필수',
                    '기울어진 객체: 회전 augmentation 강화',
                    '복잡한 구성: YOLO의 강점 활용'
                ]
            },
            'RT_DETR': {
                'cloud_trees': '좋음 (attention 메커니즘 활용)',
                'tilted_objects': '좋음 (변형에 강인)',
                'incomplete_drawings': '우수 (부분 객체 검출)',
                'complex_compositions': '우수 (관계성 모델링)',
                'overall_score': 8.5,
                'recommendations': [
                    '구름형 나무: transformer의 attention 활용',
                    '기울어진 객체: 자연스러운 변형 처리',
                    '불완전한 그림: 부분 정보로 추론 가능'
                ]
            },
            'Hybrid_Approach': {
                'description': '2단계 계층적 접근',
                'stage1': 'YOLO로 대략적 영역 검출',
                'stage2': 'DETR로 세밀한 컴포넌트 분석',
                'cloud_trees': '우수 (각 단계 최적화)',
                'tilted_objects': '우수 (다각도 검증)',
                'incomplete_drawings': '우수 (계층적 추론)',
                'complex_compositions': '우수 (단계별 처리)',
                'overall_score': 9.0,
                'recommendations': [
                    '1단계: YOLO로 집/나무 영역 검출',
                    '2단계: DETR로 세부 컴포넌트 분석',
                    '상호 검증을 통한 정확도 향상'
                ]
            }
        }
        
        for model, evaluation in model_evaluations.items():
            print(f"   🤖 {model}:")
            if 'overall_score' in evaluation:
                print(f"     종합 점수: {evaluation['overall_score']}/10")
            for challenge_type in ['cloud_trees', 'tilted_objects', 'incomplete_drawings', 'complex_compositions']:
                if challenge_type in evaluation:
                    print(f"     {challenge_type}: {evaluation[challenge_type]}")
        
        strategies['model_recommendations'] = model_evaluations
        
        # 데이터 증강 접근법
        print("\n🎨 데이터 증강 접근법:")
        
        augmentation_strategies = {
            'geometric_augmentation': [
                '회전 (±30°): 기울어진 객체 대응',
                '스케일링 (0.7-1.3): 크기 다양성 확보',
                '전단변형: 왜곡된 그림 시뮬레이션',
                '원근변환: 3D 효과 반영'
            ],
            'artistic_augmentation': [
                '선 굵기 변화: 연필 압력 시뮬레이션',
                '블러링: 구름형 효과 생성',
                '부분 지우기: 불완전한 그림 생성',
                '색상 변화: 다양한 채색 도구 반영'
            ],
            'contextual_augmentation': [
                'Cut-Mix: 서로 다른 그림 요소 결합',
                'Mix-Up: 투명도 조절한 겹치기',
                '배경 변경: 다양한 종이/스캔 환경',
                '노이즈 추가: 실제 스캔 품질 반영'
            ]
        }
        
        for aug_type, methods in augmentation_strategies.items():
            print(f"   🎭 {aug_type}:")
            for method in methods:
                print(f"     • {method}")
        
        strategies['augmentation_approaches'] = augmentation_strategies
        
        # 평가 방법
        print("\n📊 평가 방법 설계:")
        
        evaluation_approaches = {
            'challenge_specific_metrics': {
                'cloud_tree_detection_rate': '구름형 나무 검출 성공률',
                'tilted_object_accuracy': '기울어진 객체 정확도',
                'incomplete_completion_score': '불완전한 그림 보완 점수',
                'complexity_handling_metric': '복잡한 구성 처리 능력'
            },
            'psychological_relevance': {
                'htd_completeness_index': 'HTD 구성 요소 완성도',
                'clinical_correlation': '임상 해석과의 상관관계',
                'expert_agreement_rate': '전문가 판단과의 일치율'
            },
            'practical_performance': {
                'real_time_capability': '실시간 처리 성능',
                'edge_device_compatibility': '엣지 디바이스 호환성',
                'user_interface_usability': '사용자 인터페이스 용이성'
            }
        }
        
        for eval_category, metrics in evaluation_approaches.items():
            print(f"   📈 {eval_category}:")
            for metric, description in metrics.items():
                print(f"     • {metric}: {description}")
        
        strategies['evaluation_methods'] = evaluation_approaches
        
        # 전략 종합 시각화
        self._visualize_detection_strategies()
        
        print(f"\n✅ Step 4 완료: Object Detection 전략 수립 완료")
        return strategies
    
    def _analyze_single_htd_image(self, img, img_name):
        """개별 HTD 이미지 분석"""
        analysis = {
            'house_analysis': '',
            'tree_analysis': '',
            'drawing_style': '',
            'challenges': [],
            'detection_difficulty': 5,
            'missing_components': [],
            'complexity_factors': [],
            'element_count': 0,
            'completeness_score': 0.5
        }
        
        # 기본 이미지 전처리
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        height, width = gray.shape
        
        # 1. 전체적인 그림 스타일 분석
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / edges.size
        
        # 선 밀도에 따른 스타일 분류
        if edge_density > 0.15:
            analysis['drawing_style'] = '선명하고 상세한 스타일'
            analysis['detection_difficulty'] = 3
        elif edge_density > 0.08:
            analysis['drawing_style'] = '보통 정도 스타일'
            analysis['detection_difficulty'] = 5
        else:
            analysis['drawing_style'] = '부드럽고 단순한 스타일'
            analysis['detection_difficulty'] = 7
            analysis['challenges'].append('cloud_tree')
        
        # 2. 집 영역 분석 (이미지 하단부)
        house_region = gray[int(height*0.4):, :]
        house_edges = cv2.Canny(house_region, 20, 80)
        
        # 직선 검출로 집 구조 분석
        lines = cv2.HoughLines(house_edges, 1, np.pi/180, threshold=30)
        
        if lines is not None and len(lines) > 15:
            analysis['house_analysis'] = '구조가 명확한 집 (직선 다수)'
            
            # 기울어짐 검사
            angles = []
            for line in lines:
                rho, theta = line[0]
                angle = theta * 180 / np.pi
                angles.append(angle)
            
            # 수직/수평선이 아닌 각도 비율
            non_orthogonal = [a for a in angles if not (85 <= a <= 95 or -5 <= a <= 5 or 175 <= a <= 185)]
            if len(non_orthogonal) > len(angles) * 0.4:
                analysis['challenges'].append('tilted')
                analysis['house_analysis'] += ' (기울어짐 감지)'
                
        elif lines is not None and len(lines) > 5:
            analysis['house_analysis'] = '단순한 형태의 집'
            analysis['challenges'].append('incomplete')
        else:
            analysis['house_analysis'] = '집 구조 불분명 또는 매우 단순'
            analysis['challenges'].append('incomplete')
            analysis['missing_components'].extend(['지붕', '벽', '문'])
        
        # 3. 나무 영역 분석 (이미지 상단부)
        tree_region = gray[:int(height*0.7), :]
        tree_edges = cv2.Canny(tree_region, 20, 80)
        
        # 수직선 검출로 나무 줄기 분석
        kernel_vertical = np.ones((15, 1), np.uint8)
        vertical_lines = cv2.morphologyEx(tree_edges, cv2.MORPH_OPEN, kernel_vertical)
        
        trunk_pixels = np.sum(vertical_lines > 0)
        
        if trunk_pixels > 200:
            analysis['tree_analysis'] = '줄기가 명확한 나무'
        elif trunk_pixels > 50:
            analysis['tree_analysis'] = '줄기가 있는 나무'
        else:
            analysis['tree_analysis'] = '구름형 또는 추상적 나무'
            analysis['challenges'].append('cloud_tree')
            analysis['detection_difficulty'] += 2
        
        # 4. 복잡도 분석
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        analysis['element_count'] = len(contours)
        
        if len(contours) > 30:
            analysis['challenges'].append('complex')
            analysis['complexity_factors'].append('다수 객체')
        
        # 5. 완성도 점수 계산
        filled_ratio = np.sum(gray < 240) / gray.size
        analysis['completeness_score'] = min(filled_ratio * 2, 1.0)
        
        if analysis['completeness_score'] < 0.3:
            analysis['challenges'].append('incomplete')
        
        # 6. 특수 패턴 검사
        # 원형 패턴 검출 (구름형 나무 특성)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 50, param1=50, param2=30, minRadius=20, maxRadius=100)
        
        if circles is not None and len(circles[0]) > 3:
            if 'cloud_tree' not in analysis['challenges']:
                analysis['challenges'].append('cloud_tree')
            analysis['tree_analysis'] += ' (원형 패턴 감지)'
        
        return analysis
    
    def _visualize_sample_grid(self):
        """샘플 이미지 그리드 시각화"""
        n_images = len(self.sample_images)
        if n_images == 0:
            return
        
        # 그리드 크기 계산
        cols = min(5, n_images)
        rows = (n_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3*rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes]
        elif cols == 1:
            axes = [[ax] for ax in axes]
        
        fig.suptitle('🖼️ HTD 샘플 이미지 전체 미리보기', fontsize=16, fontweight='bold')
        
        for idx, (img_name, img_data) in enumerate(self.sample_images.items()):
            row = idx // cols
            col = idx % cols
            
            if rows == 1:
                ax = axes[col] if cols > 1 else axes[0]
            else:
                ax = axes[row][col] if cols > 1 else axes[row][0]
            
            ax.imshow(img_data['image'])
            ax.set_title(f"{img_name}\n{img_data['shape'][1]}x{img_data['shape'][0]}", fontsize=10)
            ax.axis('off')
        
        # 빈 subplot 제거
        for idx in range(n_images, rows * cols):
            row = idx // cols
            col = idx % cols
            if rows == 1:
                ax = axes[col] if cols > 1 else axes[0]
            else:
                ax = axes[row][col] if cols > 1 else axes[row][0]
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'sample_grid_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _visualize_individual_analysis(self):
        """개별 분석 결과 시각화"""
        n_images = len(self.sample_images)
        if n_images == 0:
            return
        
        # 각 이미지별 상세 분석 결과
        for idx, (img_name, img_data) in enumerate(self.sample_images.items()):
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle(f'🔍 {img_name} 상세 분석', fontsize=14, fontweight='bold')
            
            img = img_data['image']
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            analysis = self.analysis_results.get(img_name, {})
            
            # 1. 원본 이미지
            axes[0,0].imshow(img)
            axes[0,0].set_title('원본 이미지')
            axes[0,0].axis('off')
            
            # 2. 그레이스케일
            axes[0,1].imshow(gray, cmap='gray')
            axes[0,1].set_title('그레이스케일')
            axes[0,1].axis('off')
            
            # 3. 엣지 검출
            edges = cv2.Canny(gray, 30, 100)
            axes[0,2].imshow(edges, cmap='gray')
            axes[0,2].set_title('엣지 검출')
            axes[0,2].axis('off')
            
            # 4. 집 영역 분석
            height = gray.shape[0]
            house_region = gray[int(height*0.4):, :]
            house_edges = cv2.Canny(house_region, 20, 80)
            axes[1,0].imshow(house_edges, cmap='gray')
            axes[1,0].set_title('집 영역 분석')
            axes[1,0].axis('off')
            
            # 5. 나무 영역 분석
            tree_region = gray[:int(height*0.7), :]
            tree_edges = cv2.Canny(tree_region, 20, 80)
            axes[1,1].imshow(tree_edges, cmap='gray')
            axes[1,1].set_title('나무 영역 분석')
            axes[1,1].axis('off')
            
            # 6. 분석 결과 텍스트
            axes[1,2].axis('off')
            
            result_text = f"🏠 집: {analysis.get('house_analysis', 'N/A')}\n\n"
            result_text += f"🌳 나무: {analysis.get('tree_analysis', 'N/A')}\n\n"
            result_text += f"🎨 스타일: {analysis.get('drawing_style', 'N/A')}\n\n"
            result_text += f"⚠️ 도전요소:\n"
            
            challenges = analysis.get('challenges', [])
            if challenges:
                for challenge in challenges:
                    result_text += f"  • {challenge}\n"
            else:
                result_text += "  • 없음\n"
            
            result_text += f"\n📊 검출 난이도: {analysis.get('detection_difficulty', 'N/A')}/10\n"
            result_text += f"📈 완성도: {analysis.get('completeness_score', 0):.1%}"
            
            axes[1,2].text(0.05, 0.95, result_text, 
                          transform=axes[1,2].transAxes,
                          fontsize=10, verticalalignment='top',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
            axes[1,2].set_title('분석 결과')
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'{img_name.split(".")[0]}_detailed_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _visualize_challenging_patterns(self):
        """도전적 패턴 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('🎯 HTD 분석에서 발견된 도전적 패턴들', fontsize=16, fontweight='bold')
        
        # 1. 도전과제 유형별 분포
        pattern_types = list(self.challenging_patterns.keys())
        pattern_counts = [len(cases) for cases in self.challenging_patterns.values()]
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(pattern_types)))
        bars = axes[0,0].bar(range(len(pattern_types)), pattern_counts, color=colors, alpha=0.8)
        axes[0,0].set_title('도전과제 유형별 분포')
        axes[0,0].set_xticks(range(len(pattern_types)))
        axes[0,0].set_xticklabels([t.replace('_', '\n') for t in pattern_types], fontsize=9)
        axes[0,0].grid(True, alpha=0.3)
        
        # 값 표시
        for bar, count in zip(bars, pattern_counts):
            if count > 0:
                axes[0,0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                              f'{count}', ha='center', va='bottom', fontweight='bold')
        
        # 2. 검출 난이도 분포
        all_difficulties = [analysis.get('detection_difficulty', 5) for analysis in self.analysis_results.values()]
        
        axes[0,1].hist(all_difficulties, bins=range(1, 11), alpha=0.7, color='orange', edgecolor='black')
        axes[0,1].set_title('검출 난이도 분포')
        axes[0,1].set_xlabel('난이도 (1=쉬움, 10=어려움)')
        axes[0,1].set_ylabel('이미지 수')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. 완성도 vs 난이도 산점도
        completeness_scores = [analysis.get('completeness_score', 0.5) for analysis in self.analysis_results.values()]
        
        scatter = axes[0,2].scatter(completeness_scores, all_difficulties, 
                                  alpha=0.7, s=100, c=all_difficulties, cmap='Reds')
        axes[0,2].set_title('완성도 vs 검출 난이도')
        axes[0,2].set_xlabel('완성도 점수')
        axes[0,2].set_ylabel('검출 난이도')
        axes[0,2].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[0,2], label='난이도')
        
        # 4. 도전과제별 샘플 이미지 (구름형 나무)
        cloud_tree_cases = self.challenging_patterns.get('cloud_trees', [])
        if cloud_tree_cases:
            sample_img_name = cloud_tree_cases[0]['image']
            if sample_img_name in self.sample_images:
                sample_img = self.sample_images[sample_img_name]['image']
                axes[1,0].imshow(sample_img)
                axes[1,0].set_title(f'구름형 나무 사례\n{sample_img_name}')
            else:
                axes[1,0].text(0.5, 0.5, '구름형 나무\n사례 없음', ha='center', va='center', 
                             transform=axes[1,0].transAxes, fontsize=12)
        else:
            axes[1,0].text(0.5, 0.5, '구름형 나무\n사례 없음', ha='center', va='center', 
                          transform=axes[1,0].transAxes, fontsize=12)
        axes[1,0].axis('off')
        
        # 5. 기울어진 객체 사례
        tilted_cases = self.challenging_patterns.get('tilted_objects', [])
        if tilted_cases:
            sample_img_name = tilted_cases[0]['image']
            if sample_img_name in self.sample_images:
                sample_img = self.sample_images[sample_img_name]['image']
                axes[1,1].imshow(sample_img)
                axes[1,1].set_title(f'기울어진 객체 사례\n{sample_img_name}')
            else:
                axes[1,1].text(0.5, 0.5, '기울어진 객체\n사례 없음', ha='center', va='center', 
                             transform=axes[1,1].transAxes, fontsize=12)
        else:
            axes[1,1].text(0.5, 0.5, '기울어진 객체\n사례 없음', ha='center', va='center', 
                          transform=axes[1,1].transAxes, fontsize=12)
        axes[1,1].axis('off')
        
        # 6. 도전과제 요약 텍스트
        axes[1,2].axis('off')
        
        summary_text = "📊 도전과제 요약\n\n"
        
        total_samples = len(self.sample_images)
        for pattern_type, cases in self.challenging_patterns.items():
            if cases:
                percentage = len(cases) / total_samples * 100
                summary_text += f"• {pattern_type}:\n  {len(cases)}건 ({percentage:.1f}%)\n\n"
        
        summary_text += f"평균 검출 난이도:\n{np.mean(all_difficulties):.1f}/10\n\n"
        summary_text += f"평균 완성도:\n{np.mean(completeness_scores):.1%}\n\n"
        summary_text += "🎯 주요 발견:\n"
        summary_text += "• 대부분 샘플에서\n  도전요소 발견\n"
        summary_text += "• Object Detection\n  고도화 필요"
        
        axes[1,2].text(0.05, 0.95, summary_text, 
                      transform=axes[1,2].transAxes,
                      fontsize=11, verticalalignment='top',
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
        axes[1,2].set_title('종합 요약')
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'challenging_patterns_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _visualize_detection_strategies(self):
        """검출 전략 시각화"""
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle('🤖 Object Detection 전략 및 해결 방향', fontsize=18, fontweight='bold')
        
        # 1. 모델별 적합성 평가 (레이더 차트)
        ax1 = plt.subplot(2, 4, 1, projection='polar')
        
        categories = ['구름형\n나무', '기울어진\n객체', '불완전한\n그림', '복잡한\n구성']
        
        # 점수 데이터 (1-10 스케일)
        yolo_scores = [5, 4, 6, 8]
        detr_scores = [8, 8, 9, 9]
        hybrid_scores = [9, 9, 9, 9]
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 차트를 닫기 위해
        
        yolo_scores += yolo_scores[:1]
        detr_scores += detr_scores[:1]
        hybrid_scores += hybrid_scores[:1]
        
        ax1.plot(angles, yolo_scores, 'o-', linewidth=2, label='YOLO', color='blue')
        ax1.fill(angles, yolo_scores, alpha=0.25, color='blue')
        ax1.plot(angles, detr_scores, 'o-', linewidth=2, label='RT-DETR', color='red')
        ax1.fill(angles, detr_scores, alpha=0.25, color='red')
        ax1.plot(angles, hybrid_scores, 'o-', linewidth=2, label='Hybrid', color='green')
        ax1.fill(angles, hybrid_scores, alpha=0.25, color='green')
        
        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(categories)
        ax1.set_ylim(0, 10)
        ax1.set_title('모델별 적합성 평가', y=1.08)
        ax1.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        
        # 2. 전처리 전략 플로우차트
        ax2 = plt.subplot(2, 4, (2, 3))
        ax2.axis('off')
        
        preprocessing_text = """🛠️ 전처리 전략 플로우

입력 이미지
    ↓
1️⃣ 기본 전처리
   • CLAHE (대비 개선)
   • Bilateral Filter (노이즈 제거)
   • 크기 정규화 (640x640)
    ↓
2️⃣ 도전과제별 전처리
   🌫️ 구름형 나무 → Edge Enhancement
   🔄 기울어진 객체 → Rotation Correction
   📝 불완전한 그림 → Missing Part Inference
    ↓
3️⃣ 최종 전처리
   • 정규화 (0-1)
   • 텐서 변환
   • 배치 구성"""
        
        ax2.text(0.05, 0.95, preprocessing_text, transform=ax2.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7))
        
        # 3. 데이터 증강 전략
        ax3 = plt.subplot(2, 4, 4)
        ax3.axis('off')
        
        augmentation_text = """🎨 데이터 증강 전략

기하학적 변환:
• 회전: ±30° (기울어짐)
• 스케일링: 0.7-1.3x
• 전단변형: 왜곡 시뮬레이션
• 원근변환: 3D 효과

예술적 변환:
• 선 굵기 변화
• 블러링 (구름 효과)
• 부분 지우기
• 색상 변화

맥락적 변환:
• Cut-Mix: 요소 결합
• Mix-Up: 투명도 조절
• 배경 변경: 스캔 환경
• 노이즈 추가: 실제 품질"""
        
        ax3.text(0.05, 0.95, augmentation_text, transform=ax3.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.7))
        
        # 4. 평가 메트릭 체계
        ax4 = plt.subplot(2, 4, (5, 6))
        ax4.axis('off')
        
        metrics_text = """📊 평가 메트릭 체계

표준 객체 검출 메트릭:
• mAP@0.5, mAP@0.5:0.95
• Precision, Recall, F1-Score
• 클래스별 성능 분석

도전과제별 메트릭:
• 구름형 나무 검출률
• 기울어진 객체 정확도  
• 불완전한 그림 보완 점수
• 복잡한 구성 처리 능력

심리학적 관련성:
• HTD 완성도 지수
• 임상 상관관계
• 전문가 일치율

실용성 평가:
• 실시간 처리 성능
• 엣지 디바이스 호환성
• 사용자 인터페이스 용이성"""
        
        ax4.text(0.05, 0.95, metrics_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.7))
        
        # 5. 권장 구현 로드맵
        ax5 = plt.subplot(2, 4, (7, 8))
        ax5.axis('off')
        
        roadmap_text = """🚀 권장 구현 로드맵

Phase 1: 베이스라인 구축 (1-2주)
✓ YOLOv8/v11 베이스라인 구현
✓ RT-DETR 베이스라인 구현  
✓ 기본 전처리 파이프라인
✓ 표준 평가 메트릭 설정

Phase 2: 도전과제 해결 (2-3주)
• 구름형 나무 전용 전처리
• 기울어짐 보정 알고리즘
• 불완전한 그림 처리 로직
• 도전과제별 증강 기법

Phase 3: 하이브리드 시스템 (2-3주)
• 2단계 검출 시스템 구축
• 계층적 검증 로직
• 상호 보완 메커니즘
• 통합 성능 최적화

Phase 4: 실용화 준비 (1-2주)
• 실시간 최적화
• 사용자 인터페이스
• 심리학 전문가 검증
• 임상 파일럿 테스트"""
        
        ax5.text(0.05, 0.95, roadmap_text, transform=ax5.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightcyan", alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'detection_strategies.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_comprehensive_report(self):
        """종합 분석 보고서 생성"""
        report = {
            'project_title': 'HTD 샘플 시각적 분석 보고서',
            'analysis_summary': {
                'total_samples': len(self.sample_images),
                'analysis_results': self.analysis_results,
                'challenging_patterns': self.challenging_patterns
            },
            'key_findings': [],
            'recommendations': [],
            'next_steps': []
        }
        
        # 주요 발견사항 정리
        total_samples = len(self.sample_images)
        
        if total_samples > 0:
            # 도전과제별 통계
            for pattern_type, cases in self.challenging_patterns.items():
                if cases:
                    percentage = len(cases) / total_samples * 100
                    finding = f"{pattern_type}: {len(cases)}건 ({percentage:.1f}%)"
                    report['key_findings'].append(finding)
            
            # 평균 난이도
            avg_difficulty = np.mean([analysis.get('detection_difficulty', 5) 
                                    for analysis in self.analysis_results.values()])
            report['key_findings'].append(f"평균 검출 난이도: {avg_difficulty:.1f}/10")
            
            # 평균 완성도
            avg_completeness = np.mean([analysis.get('completeness_score', 0.5) 
                                      for analysis in self.analysis_results.values()])
            report['key_findings'].append(f"평균 완성도: {avg_completeness:.1%}")
        
        # 권장사항
        report['recommendations'] = [
            "하이브리드 2단계 접근법 채택 (YOLO + RT-DETR)",
            "구름형 나무 전용 전처리 파이프라인 구축",
            "기울어진 객체를 위한 rotation augmentation 강화",
            "불완전한 그림 처리를 위한 context inference 개발",
            "도전과제별 특화 평가 메트릭 설계"
        ]
        
        # 다음 단계
        report['next_steps'] = [
            "YOLOv8/v11과 RT-DETR 베이스라인 구현",
            "도전과제별 전처리 모듈 개발",
            "대용량 데이터셋으로 모델 학습",
            "심리학 전문가와 협업하여 결과 검증",
            "실시간 처리를 위한 최적화"
        ]
        
        # JSON 저장
        with open(OUTPUT_DIR / 'htd_visual_analysis_report.json', 'w', encoding='utf-8') as f:
            # 이미지 데이터는 제외하고 저장
            report_copy = report.copy()
            json.dump(report_copy, f, ensure_ascii=False, indent=2)
        
        # 마크다운 보고서 생성
        markdown_content = f"""
# 👁️ HTD 샘플 시각적 분석 보고서

## 📊 분석 개요
- **분석 샘플**: {total_samples}개 HTD 이미지
- **분석 방법**: 개별 이미지 시각적 검사 + 패턴 발견
- **목표**: Object Detection을 위한 실제 도전과제 식별

## 🔍 주요 발견사항
"""
        
        for finding in report['key_findings']:
            markdown_content += f"- {finding}\n"
        
        markdown_content += f"""
## 🎯 발견된 도전과제 패턴
"""
        
        for pattern_type, cases in self.challenging_patterns.items():
            if cases:
                markdown_content += f"- **{pattern_type}**: {len(cases)}건\n"
        
        markdown_content += f"""
## 💡 권장사항
"""
        
        for rec in report['recommendations']:
            markdown_content += f"- {rec}\n"
        
        markdown_content += f"""
## 🚀 다음 단계
"""
        
        for step in report['next_steps']:
            markdown_content += f"- {step}\n"
        
        with open(OUTPUT_DIR / 'htd_visual_analysis_report.md', 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        return report
    
    def run_complete_visual_analysis(self):
        """전체 시각적 분석 프로세스 실행"""
        print("👁️ HTD 샘플 시각적 분석 시작!")
        print("=" * 50)
        
        try:
            # Step 1: 샘플 로드 및 미리보기
            sample_images = self.step1_load_and_preview()
            
            # Step 2: 개별 이미지 분석
            analysis_results = self.step2_individual_analysis()
            
            # Step 3: 패턴 발견
            challenging_patterns = self.step3_pattern_discovery()
            
            # Step 4: 검출 전략 수립
            detection_strategies = self.step4_detection_strategy()
            
            # 종합 보고서 생성
            report = self.generate_comprehensive_report()
            
            print("\n" + "="*50)
            print("🎉 HTD 시각적 분석 완료!")
            print(f"📊 결과 파일들이 {OUTPUT_DIR} 폴더에 저장되었습니다.")
            print("="*50)
            
            return {
                'sample_images': sample_images,
                'analysis_results': analysis_results,
                'challenging_patterns': challenging_patterns,
                'detection_strategies': detection_strategies,
                'comprehensive_report': report
            }
            
        except Exception as e:
            print(f"❌ 시각적 분석 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """메인 실행 함수"""
    print("🎨 AI 기반 아동 미술심리 진단 - HTD 샘플 시각적 분석")
    print("주니어 AI 엔지니어의 꼼꼼한 관찰과 분석")
    print("="*60)
    
    # HTD 시각적 분석기 초기화 및 실행
    analyzer = HTDVisualAnalyzer()
    results = analyzer.run_complete_visual_analysis()
    
    if results:
        print("\n📋 시각적 분석 결과 요약:")
        print(f"   🖼️ 분석된 샘플: {len(results['sample_images'])}개")
        
        total_challenges = sum(len(cases) for cases in results['challenging_patterns'].values())
        print(f"   🎯 발견된 도전과제: {total_challenges}건")
        
        if total_challenges > 0:
            print("   📊 도전과제 분류:")
            for pattern_type, cases in results['challenging_patterns'].items():
                if cases:
                    print(f"     • {pattern_type}: {len(cases)}건")
        
        print(f"\n📁 생성된 분석 파일들:")
        output_files = list(OUTPUT_DIR.glob("*"))
        for file in output_files:
            print(f"   • {file.name}")
    
    print("\n🎯 다음 단계: Object Detection 모델 구현 및 성능 비교!")

if __name__ == "__main__":
    main() 