#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIHub JSON → YOLO 포맷 변환 스크립트

AIHub의 아동 미술심리 진단 데이터를 YOLO 학습용 포맷으로 변환합니다.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2
import numpy as np
from tqdm import tqdm
import yaml
import argparse
from PIL import Image
from pathlib import Path
from typing import Tuple

# 설정
BASE_PATH = Path("266.AI 기반 아동 미술심리 진단을 위한 그림 데이터 구축/01-1.정식개방데이터")
OUTPUT_PATH = Path("yolo_dataset")

KOR_LABEL_MAP = {
    "꽃": {"eng": "flower", "id": 0},
    "나무": {"eng": "tree", "id": 1},
    "구름": {"eng": "cloud", "id": 2},
    "태양": {"eng": "sun", "id": 3},

    "집전체": {"eng": "house", "id": 4},
    "지붕": {"eng": "roof", "id": 5},
    "집벽": {"eng": "wall", "id": 6},
    "문": {"eng": "door", "id": 7},
    "창문": {"eng": "window", "id": 8},
    "굴뚝": {"eng": "chimney", "id": 9},
    "연기": {"eng": "smoke", "id": 10},
    "울타리": {"eng": "fence", "id": 11},
    "길": {"eng": "road", "id": 12},
    "연못": {"eng": "pond", "id": 13},
    "산": {"eng": "mountain", "id": 14},
    "잔디": {"eng": "grass", "id": 15},

    "나무전체": {"eng": "whole_tree", "id": 16},
    "기둥": {"eng": "trunk", "id": 17},
    "수관": {"eng": "canopy", "id": 18},
    "가지": {"eng": "branch", "id": 19},
    "뿌리": {"eng": "root", "id": 20},
    "나뭇잎": {"eng": "leaf", "id": 21},
    "열매": {"eng": "fruit", "id": 22},
    "그네": {"eng": "swing", "id": 23},
    "새": {"eng": "bird", "id": 24},
    "다람쥐": {"eng": "squirrel", "id": 25},
    "달": {"eng": "moon", "id": 26},
    "별": {"eng": "star", "id": 27},
}


CLASS_NAMES_EN = [v["eng"] for v in sorted(KOR_LABEL_MAP.values(), key=lambda x: x["id"])]
# 클래스 매핑 생성 (한글 라벨 -> 영어 라벨 ID)
CLASS_MAPPING = {}
for kor_label, info in KOR_LABEL_MAP.items():
    CLASS_MAPPING[kor_label] = info["id"]

def convert_bbox_to_yolo(x: int, y: int, w: int, h: int, img_width: int, img_height: int) -> Tuple[float, float, float, float]:
    """
    AIHub bbox 형식 (x, y, w, h)을 YOLO 형식 (center_x, center_y, width, height)으로 변환
    모든 값은 이미지 크기로 정규화됨 (0~1)
    """
    # 중심점 계산
    center_x = (x + w / 2) / img_width
    center_y = (y + h / 2) / img_height
    
    # 너비, 높이 정규화
    norm_width = w / img_width
    norm_height = h / img_height
    
    return center_x, center_y, norm_width, norm_height

def validate_bbox(center_x: float, center_y: float, width: float, height: float) -> bool:
    """
    YOLO bbox가 유효한지 검증
    """
    # 좌표가 0~1 범위 내에 있는지 확인
    if not (0 <= center_x <= 1 and 0 <= center_y <= 1):
        return False
    
    # 너비, 높이가 양수이고 1을 넘지 않는지 확인
    if not (0 < width <= 1 and 0 < height <= 1):
        return False
    
    # bbox가 이미지 경계를 벗어나지 않는지 확인
    half_w, half_h = width / 2, height / 2
    if (center_x - half_w < 0 or center_x + half_w > 1 or 
        center_y - half_h < 0 or center_y + half_h > 1):
        return False
    
    return True

def get_image_size(image_path: Path) -> Tuple[int, int]:
    """
    이미지 크기 반환 (width, height) — PIL 사용, 한글 경로 대응
    """
    try:
        with Image.open(image_path) as img:
            return img.width, img.height
    except Exception as e:
        print(f"이미지 크기 확인 실패: {image_path}, 에러: {e}")
        return None, None


def process_json_file(json_path: Path, image_base_path: Path, output_images_path: Path, output_labels_path: Path) -> Dict:
    """
    단일 JSON 파일을 처리하여 YOLO 포맷으로 변환
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 이미지 경로 추출 및 수정
        img_relative_path = data['meta']['img_path']
        img_filename = Path(img_relative_path).name
        img_path = image_base_path / img_filename
        
        # 이미지 존재 확인
        if not img_path.exists():
            return {"status": "error", "message": f"이미지 파일 없음: {img_path}"}
        
        # 이미지 크기 확인
        img_width, img_height = get_image_size(img_path)
        if img_width is None or img_height is None:
            return {"status": "error", "message": f"이미지 크기 확인 실패: {img_path}"}
        
        # YOLO 라벨 생성
        yolo_labels = []
        valid_bbox_count = 0
        invalid_bbox_count = 0
        
        for bbox in data['annotations']['bbox']:
            label = bbox['label']
            
            # 클래스 매핑 확인
            if label not in CLASS_MAPPING:
                print(f"알 수 없는 라벨: {label} in {json_path}")
                continue
            
            class_id = CLASS_MAPPING[label]
            
            # bbox 변환
            center_x, center_y, width, height = convert_bbox_to_yolo(
                bbox['x'], bbox['y'], bbox['w'], bbox['h'], img_width, img_height
            )
            
            # bbox 유효성 검사
            if validate_bbox(center_x, center_y, width, height):
                yolo_labels.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")
                valid_bbox_count += 1
            else:
                invalid_bbox_count += 1
                print(f"유효하지 않은 bbox: {label} in {json_path}")
        
        # 유효한 bbox가 없으면 건너뛰기
        if not yolo_labels:
            return {"status": "skip", "message": f"유효한 bbox 없음: {json_path}"}
        
        # 파일 저장
        # 이미지 복사
        output_img_path = output_images_path / img_filename
        shutil.copy2(img_path, output_img_path)
        
        # 라벨 저장
        label_filename = img_filename.replace('.jpg', '.txt')
        output_label_path = output_labels_path / label_filename
        
        with open(output_label_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_labels))
        
        return {
            "status": "success", 
            "image_path": str(output_img_path),
            "label_path": str(output_label_path),
            "valid_bbox_count": valid_bbox_count,
            "invalid_bbox_count": invalid_bbox_count
        }
        
    except Exception as e:
        return {"status": "error", "message": f"처리 실패: {json_path}, 에러: {e}"}

def create_yolo_dataset(base_path: Path, output_path: Path):
    """
    전체 데이터셋을 YOLO 포맷으로 변환
    """
    # 출력 디렉토리 생성
    for split in ['train', 'val']:
        for subdir in ['images', 'labels']:
            (OUTPUT_PATH / split / subdir).mkdir(parents=True, exist_ok=True)
    
    # 통계
    stats = {
        'train': {'success': 0, 'error': 0, 'skip': 0, 'total_bbox': 0, 'invalid_bbox': 0},
        'val': {'success': 0, 'error': 0, 'skip': 0, 'total_bbox': 0, 'invalid_bbox': 0}
    }
    
    # Training 데이터 처리
    print("Training 데이터 처리 중...")
    
    # 나무 데이터
    train_tree_json_path = BASE_PATH / "Training" / "라벨링데이터" / "나무"
    train_tree_img_path = BASE_PATH / "Training" / "원천데이터" / "나무"
    
    for json_file in tqdm(list(train_tree_json_path.glob("*.json")), desc="나무 Training"):
        result = process_json_file(
            json_file, 
            train_tree_img_path, 
            OUTPUT_PATH / "train" / "images", 
            OUTPUT_PATH / "train" / "labels"
        )
        
        stats['train'][result['status']] += 1
        if result['status'] == 'success':
            stats['train']['total_bbox'] += result['valid_bbox_count']
            stats['train']['invalid_bbox'] += result['invalid_bbox_count']
    
    # 집 데이터
    train_house_json_path = BASE_PATH / "Training" / "라벨링데이터" / "집"
    train_house_img_path = BASE_PATH / "Training" / "원천데이터" / "집"
    
    for json_file in tqdm(list(train_house_json_path.glob("*.json")), desc="집 Training"):
        result = process_json_file(
            json_file, 
            train_house_img_path, 
            OUTPUT_PATH / "train" / "images", 
            OUTPUT_PATH / "train" / "labels"
        )
        
        stats['train'][result['status']] += 1
        if result['status'] == 'success':
            stats['train']['total_bbox'] += result['valid_bbox_count']
            stats['train']['invalid_bbox'] += result['invalid_bbox_count']
    
    # Validation 데이터 처리
    print("\nValidation 데이터 처리 중...")
    
    # 나무 데이터
    val_tree_json_path = BASE_PATH / "Validation" / "라벨링데이터" / "나무"
    val_tree_img_path = BASE_PATH / "Validation" / "원천데이터" / "나무"
    
    for json_file in tqdm(list(val_tree_json_path.glob("*.json")), desc="나무 Validation"):
        result = process_json_file(
            json_file, 
            val_tree_img_path, 
            OUTPUT_PATH / "val" / "images", 
            OUTPUT_PATH / "val" / "labels"
        )
        
        stats['val'][result['status']] += 1
        if result['status'] == 'success':
            stats['val']['total_bbox'] += result['valid_bbox_count']
            stats['val']['invalid_bbox'] += result['invalid_bbox_count']
    
    # 집 데이터
    val_house_json_path = BASE_PATH / "Validation" / "라벨링데이터" / "집"
    val_house_img_path = BASE_PATH / "Validation" / "원천데이터" / "집"
    
    for json_file in tqdm(list(val_house_json_path.glob("*.json")), desc="집 Validation"):
        result = process_json_file(
            json_file, 
            val_house_img_path, 
            OUTPUT_PATH / "val" / "images", 
            OUTPUT_PATH / "val" / "labels"
        )
        
        stats['val'][result['status']] += 1
        if result['status'] == 'success':
            stats['val']['total_bbox'] += result['valid_bbox_count']
            stats['val']['invalid_bbox'] += result['invalid_bbox_count']
    
    return stats

def create_dataset_yaml(output_path):
    """
    YOLO dataset.yaml 파일 생성
    """
    dataset_config = {
        'path': str(OUTPUT_PATH.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': len(CLASS_NAMES_EN),
        'names': CLASS_NAMES_EN
    }
    
    with open(OUTPUT_PATH / 'dataset.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"dataset.yaml 생성 완료: {OUTPUT_PATH / 'dataset.yaml'}")

def validate_dataset(output_path: Path):
    """
    변환된 데이터셋 유효성 검사
    """
    print("\n=== 데이터셋 유효성 검사 ===")
    
    for split in ['train', 'val']:
        images_path = OUTPUT_PATH / split / "images"
        labels_path = OUTPUT_PATH / split / "labels"
        
        image_files = list(images_path.glob("*.jpg"))
        label_files = list(labels_path.glob("*.txt"))
        
        print(f"\n{split.upper()}:")
        print(f"  이미지 파일 수: {len(image_files)}")
        print(f"  라벨 파일 수: {len(label_files)}")
        
        # 매칭 검사
        image_names = {f.stem for f in image_files}
        label_names = {f.stem for f in label_files}
        
        missing_labels = image_names - label_names
        missing_images = label_names - image_names
        
        if missing_labels:
            print(f"  라벨 없는 이미지: {len(missing_labels)}개")
        if missing_images:
            print(f"  이미지 없는 라벨: {len(missing_images)}개")
        
        # 라벨 내용 검사
        total_bbox = 0
        invalid_files = 0
        
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                    
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        print(f"  잘못된 라벨 형식: {label_file}")
                        invalid_files += 1
                        break
                    
                    class_id = int(parts[0])
                    if not (0 <= class_id < len(CLASS_NAMES_EN)):
                        print(f"  잘못된 클래스 ID: {class_id} in {label_file}")
                        invalid_files += 1
                        break
                    
                    total_bbox += 1
                    
            except Exception as e:
                print(f"  라벨 파일 읽기 실패: {label_file}, 에러: {e}")
                invalid_files += 1
        
        print(f"  총 bbox 수: {total_bbox}")
        print(f"  잘못된 파일 수: {invalid_files}")


def main():
    parser = argparse.ArgumentParser(description='AIHub JSON을 YOLO 포맷으로 변환')
    parser.add_argument('--base-path', type=str, default="266.AI 기반 아동 미술심리 진단을 위한 그림 데이터 구축/01-1.정식개방데이터", 
                        help='AIHub 데이터 기본 경로')
    parser.add_argument('--output-path', type=str, default="yolo_dataset", 
                        help='출력 경로')
    parser.add_argument('--validate-only', action='store_true', 
                        help='기존 데이터셋 유효성만 검사')

    args = parser.parse_args()

    base_path = Path(args.base_path)
    output_path = Path(args.output_path)

    print(f"\n📁 AIHub JSON → YOLO 변환 시작")
    print(f"📂 기본 경로: {base_path}")
    print(f"📦 출력 경로: {output_path}")
    print(f"📊 총 클래스 수: {len(CLASS_NAMES_EN)}")

    if args.validate_only:
        validate_dataset(output_path)
        return

    # 데이터셋 변환
    stats = create_yolo_dataset(base_path, output_path)

    # dataset.yaml 생성
    create_dataset_yaml(output_path)

    # 결과 출력
    print("\n=== 변환 결과 ===")
    for split, split_stats in stats.items():
        print(f"\n[{split.upper()}]")
        print(f"  ✅ 성공          : {split_stats['success']}")
        print(f"  ⚠️ 에러          : {split_stats['error']}")
        print(f"  ⏭️ 건너뜀         : {split_stats['skip']}")
        print(f"  📦 유효 bbox     : {split_stats['total_bbox']}")
        print(f"  ❌ 무효 bbox     : {split_stats['invalid_bbox']}")

    # 유효성 검사
    validate_dataset(output_path)
    print(f"\n✅ 변환 완료! 결과 저장 위치: {output_path.absolute()}")



if __name__ == "__main__":
    main() 