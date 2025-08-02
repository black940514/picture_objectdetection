#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DETR 모델 학습 구현

실제 DETR 모델을 학습하기 위한 구체적인 구현 코드입니다.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import DetrForObjectDetection, DetrImageProcessor
from transformers import TrainingArguments, Trainer
import json
from PIL import Image
import numpy as np
from pathlib import Path
import yaml

class YOLODatasetForDETR(Dataset):
    """YOLO 형식 데이터를 DETR용으로 변환하는 데이터셋"""
    
    def __init__(self, images_dir, labels_dir, processor, transform=None):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.processor = processor
        self.transform = transform
        
        # 이미지 파일 목록
        self.image_files = list(self.images_dir.glob("*.jpg"))
        
        # 클래스 매핑
        self.class_mapping = {
            "꽃": 0, "나무": 1, "구름": 2, "태양": 3,
            "집전체": 4, "지붕": 5, "집벽": 6, "문": 7, "창문": 8, "굴뚝": 9,
            "연기": 10, "울타리": 11, "길": 12, "연못": 13, "산": 14, "잔디": 15,
            "나무전체": 16, "기둥": 17, "수관": 18, "가지": 19, "뿌리": 20,
            "나뭇잎": 21, "열매": 22, "그네": 23, "새": 24, "다람쥐": 25,
            "달": 26, "별": 27
        }
        
        print(f"📊 데이터셋 로드: {len(self.image_files)}개 이미지")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 이미지 로드
        image_path = self.image_files[idx]
        image = Image.open(image_path).convert("RGB")
        
        # 라벨 파일 경로
        label_path = self.labels_dir / f"{image_path.stem}.txt"
        
        # 바운딩 박스와 라벨 로드
        boxes = []
        labels = []
        
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        center_x = float(parts[1])
                        center_y = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # YOLO 형식을 DETR 형식으로 변환
                        x1 = center_x - width / 2
                        y1 = center_y - height / 2
                        x2 = center_x + width / 2
                        y2 = center_y + height / 2
                        
                        boxes.append([x1, y1, x2, y2])
                        labels.append(class_id)
        
        # DETR 프로세서로 전처리
        encoding = self.processor(
            images=image,
            annotations={
                "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
                "labels": torch.tensor(labels, dtype=torch.long) if labels else torch.zeros(0, dtype=torch.long)
            },
            return_tensors="pt"
        )
        
        # 배치 차원 제거
        for key, val in encoding.items():
            encoding[key] = val.squeeze(0)
        
        return encoding

class DETRTrainer:
    """DETR 모델 학습기"""
    
    def __init__(self, dataset_config_path):
        self.dataset_config_path = Path(dataset_config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 데이터셋 설정 로드
        with open(self.dataset_config_path, 'r', encoding='utf-8') as f:
            self.dataset_config = yaml.safe_load(f)
        
        # DETR 모델과 프로세서 로드
        self.model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=len(self.dataset_config['names']),
            ignore_mismatched_sizes=True
        )
        self.processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        
        print(f"✅ DETR 모델 로드 완료 (클래스 수: {len(self.dataset_config['names'])})")
    
    def create_datasets(self):
        """훈련 및 검증 데이터셋 생성"""
        print("📊 데이터셋 생성 중...")
        
        # 훈련 데이터셋
        train_dataset = YOLODatasetForDETR(
            images_dir=self.dataset_config['train'],
            labels_dir=self.dataset_config['train'].replace('/images/', '/labels/'),
            processor=self.processor
        )
        
        # 검증 데이터셋
        val_dataset = YOLODatasetForDETR(
            images_dir=self.dataset_config['val'],
            labels_dir=self.dataset_config['val'].replace('/images/', '/labels/'),
            processor=self.processor
        )
        
        print(f"✅ 데이터셋 생성 완료")
        print(f"   훈련: {len(train_dataset)}개")
        print(f"   검증: {len(val_dataset)}개")
        
        return train_dataset, val_dataset
    
    def train(self, epochs=50, batch_size=4, learning_rate=5e-5):
        """모델 학습"""
        print(f"🚀 DETR 모델 학습 시작")
        print(f"   에포크: {epochs}")
        print(f"   배치 크기: {batch_size}")
        print(f"   학습률: {learning_rate}")
        
        # 데이터셋 생성
        train_dataset, val_dataset = self.create_datasets()
        
        # 학습 설정
        training_args = TrainingArguments(
            output_dir="./detr_results",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_steps=500,
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_num_workers=4,
            remove_unused_columns=False,
        )
        
        # 트레이너 생성
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.processor,
        )
        
        # 학습 실행
        trainer.train()
        
        # 최고 모델 저장
        trainer.save_model("./detr_best_model")
        self.processor.save_pretrained("./detr_best_model")
        
        print("✅ DETR 학습 완료!")
        print("📁 모델 저장: ./detr_best_model/")
        
        return trainer

def main():
    """메인 함수"""
    print("🔬 DETR 모델 학습")
    print("=" * 40)
    
    # 데이터셋 설정 파일 경로
    dataset_config = "yolo_dataset/dataset.yaml"
    
    if not os.path.exists(dataset_config):
        print(f"❌ 데이터셋 설정 파일 없음: {dataset_config}")
        print("먼저 'python aihub_to_yolo_converter.py'를 실행하세요!")
        return
    
    # DETR 트레이너 생성
    trainer = DETRTrainer(dataset_config)
    
    # 모델 학습
    trainer.train(epochs=50, batch_size=4, learning_rate=5e-5)

if __name__ == "__main__":
    main() 