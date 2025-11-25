import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
from typing import List, Tuple, Optional, Dict
import open_clip

from src.data.parser import ObjectData


class ObjectEncoder:
    def __init__(self, image_dir: Optional[str] = None, use_visual: bool = True):
        self.image_dir = image_dir
        self.use_visual = use_visual
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if use_visual:
            self.visual_model, _, self.visual_preprocess = open_clip.create_model_and_transforms(
                'ViT-B-32', pretrained='openai'
            )
            self.visual_model = self.visual_model.to(self.device)
            self.visual_model.eval()
            self.visual_feature_dim = 512
        else:
            self.visual_model = None
            self.visual_feature_dim = 0
        
        self.color_vocab = [
            'black', 'white', 'red', 'blue', 'green', 'yellow', 'orange',
            'yellow-orange', 'silver', 'grey', 'gray', 'silver-grey',
            'brown', 'pink', 'purple', 'unknown'
        ]
        
        self.category_vocab = ['car', 'truck', 'bus', 'van', 'unknown']
    
    def encode_structured_features(
        self,
        objects: List[ObjectData],
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> torch.Tensor:
        features = []
        
        for obj in objects:
            obj_features = []
            
            obj_features.extend([
                obj.height / 5.0,
                obj.width / 5.0,
                obj.length / 10.0
            ])
            
            obj_features.extend([
                obj.position_3d[0] / 200.0,
                obj.position_3d[1] / 200.0,
                obj.position_3d[2] / 200.0
            ])
            
            rotation_norm = np.sin(obj.rotation)
            obj_features.append(rotation_norm)
            
            color_idx = self.color_vocab.index(obj.color.lower()) if obj.color.lower() in self.color_vocab else len(self.color_vocab) - 1
            color_onehot = [0.0] * len(self.color_vocab)
            color_onehot[color_idx] = 1.0
            obj_features.extend(color_onehot)
            
            category_idx = self.category_vocab.index(obj.category.lower()) if obj.category.lower() in self.category_vocab else len(self.category_vocab) - 1
            category_onehot = [0.0] * len(self.category_vocab)
            category_onehot[category_idx] = 1.0
            obj_features.extend(category_onehot)
            
            obj_features.extend([
                float(obj.occlusion_1),
                float(obj.occlusion_2),
                float(obj.is_occluded)
            ])
            
            bbox_center = obj.bbox_center
            if image_width and image_height:
                obj_features.extend([
                    bbox_center[0] / image_width,
                    bbox_center[1] / image_height
                ])
            else:
                obj_features.extend([
                    bbox_center[0] / 2000.0,
                    bbox_center[1] / 2000.0
                ])
            
            bbox_w = obj.bbox_2d[2] - obj.bbox_2d[0]
            bbox_h = obj.bbox_2d[3] - obj.bbox_2d[1]
            if image_width and image_height:
                obj_features.extend([
                    bbox_w / image_width,
                    bbox_h / image_height
                ])
            else:
                obj_features.extend([
                    bbox_w / 2000.0,
                    bbox_h / 2000.0
                ])
            
            features.append(obj_features)
        
        return torch.tensor(features, dtype=torch.float32)
    
    def encode_visual_features(
        self,
        objects: List[ObjectData],
        image_path: str
    ) -> torch.Tensor:
        if not self.use_visual or self.visual_model is None:
            return torch.zeros(len(objects), self.visual_feature_dim)
        
        try:
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
        except Exception as e:
            print(f"Warning: Failed to load image {image_path}: {e}")
            return torch.zeros(len(objects), self.visual_feature_dim)
        
        visual_features = []
        
        with torch.no_grad():
            for obj in objects:
                x1, y1, x2, y2 = [int(coord) for coord in obj.bbox_2d]
                x1 = max(0, min(x1, image_np.shape[1] - 1))
                y1 = max(0, min(y1, image_np.shape[0] - 1))
                x2 = max(x1 + 1, min(x2, image_np.shape[1]))
                y2 = max(y1 + 1, min(y2, image_np.shape[0]))
                
                if x2 <= x1 or y2 <= y1:
                    visual_features.append(torch.zeros(self.visual_feature_dim))
                    continue
                
                crop = image_np[y1:y2, x1:x2]
                crop_pil = Image.fromarray(crop)
                
                crop_tensor = self.visual_preprocess(crop_pil).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    visual_feat = self.visual_model.encode_image(crop_tensor)
                    visual_feat = visual_feat / visual_feat.norm(dim=-1, keepdim=True)
                    visual_features.append(visual_feat.squeeze(0).cpu())
        
        if visual_features:
            return torch.stack(visual_features)
        else:
            return torch.zeros(len(objects), self.visual_feature_dim)
    
    def encode(
        self,
        objects: List[ObjectData],
        image_path: Optional[str] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        structured_features = self.encode_structured_features(
            objects, image_width, image_height
        )
        
        if self.use_visual and image_path:
            visual_features = self.encode_visual_features(objects, image_path)
        else:
            visual_features = torch.zeros(len(objects), self.visual_feature_dim)
        
        return structured_features, visual_features
    
    def get_structured_feature_dim(self) -> int:
        return 3 + 3 + 1 + len(self.color_vocab) + len(self.category_vocab) + 3 + 2 + 2
    
    def get_visual_feature_dim(self) -> int:
        return self.visual_feature_dim
    
    def get_total_feature_dim(self) -> int:
        return self.get_structured_feature_dim() + self.get_visual_feature_dim()


def get_image_size(image_path: str) -> Tuple[int, int]:
    try:
        image = Image.open(image_path)
        return image.size
    except Exception:
        return None, None

