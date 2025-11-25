import json
import ast
import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ObjectData:
    category: str
    occlusion_1: int
    occlusion_2: int
    confidence: float
    bbox_2d: Tuple[float, float, float, float]
    height: float
    width: float
    length: float
    position_3d: Tuple[float, float, float]
    rotation: float
    color: str
    
    @property
    def bbox_center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_2d
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    @property
    def is_occluded(self) -> bool:
        return self.occlusion_1 == 1 or self.occlusion_2 == 1


def parse_object_string(obj_str: str) -> ObjectData:
    parts = obj_str.strip().split()
    
    if len(parts) < 15:
        raise ValueError(f"Invalid object string format: {obj_str}")
    
    category = parts[0]
    occlusion_1 = int(parts[1])
    occlusion_2 = int(parts[2])
    confidence = float(parts[3])
    bbox_2d = (float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]))
    height = float(parts[8])
    width = float(parts[9])
    length = float(parts[10])
    position_3d = (float(parts[11]), float(parts[12]), float(parts[13]))
    rotation = float(parts[14])
    color = parts[15] if len(parts) > 15 else ""
    
    return ObjectData(
        category=category,
        occlusion_1=occlusion_1,
        occlusion_2=occlusion_2,
        confidence=confidence,
        bbox_2d=bbox_2d,
        height=height,
        width=width,
        length=length,
        position_3d=position_3d,
        rotation=rotation,
        color=color
    )


def parse_training_json(json_path: str) -> List[Dict]:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    annotations = []
    if isinstance(data, list) and len(data) > 0:
        # First element contains annotations
        ann_list = data[0] if isinstance(data[0], list) else []
        
        for ann in ann_list:
            if not isinstance(ann, dict):
                continue
                
            ann_id = ann.get('ann_id', -1)
            description = ann.get('public_description', '')
            label_3 = ann.get('label_3', [])
            
            parsed_objects = []
            for obj_str in label_3:
                try:
                    if isinstance(obj_str, str):
                        obj_list = ast.literal_eval(obj_str)
                        if isinstance(obj_list, list) and len(obj_list) >= 16:
                            obj_reconstructed = f"{obj_list[0]} {obj_list[1]} {obj_list[2]} {obj_list[3]} {obj_list[4]} {obj_list[5]} {obj_list[6]} {obj_list[7]} {obj_list[8]} {obj_list[9]} {obj_list[10]} {obj_list[11]} {obj_list[12]} {obj_list[13]} {obj_list[14]} {obj_list[15]}"
                            parsed_obj = parse_object_string(obj_reconstructed)
                            parsed_objects.append(parsed_obj)
                except Exception as e:
                    print(f"Warning: Failed to parse object: {obj_str}, error: {e}")
                    continue
            
            annotations.append({
                'ann_id': ann_id,
                'description': description,
                'objects': parsed_objects,
                'image_file_name': ann.get('image_file_name', '')
            })
    
    return annotations


def parse_test_json(json_path: str) -> Dict:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    descriptions = data.get('public_description', [])
    test_data = data.get('test_data', [])
    
    parsed_objects = []
    for obj_str in test_data:
        try:
            parsed_obj = parse_object_string(obj_str)
            parsed_objects.append(parsed_obj)
        except Exception as e:
            print(f"Warning: Failed to parse object: {obj_str}, error: {e}")
            continue
    
    return {
        'descriptions': descriptions,
        'objects': parsed_objects,
        'json_path': json_path
    }


def load_training_dataset(train_dir: str) -> List[Dict]:
    all_annotations = []
    
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    
    json_files = [f for f in os.listdir(train_dir) if f.endswith('.json')]
    
    for json_file in json_files:
        json_path = os.path.join(train_dir, json_file)
        try:
            annotations = parse_training_json(json_path)
            for ann in annotations:
                ann['source_file'] = json_file
            all_annotations.extend(annotations)
        except Exception as e:
            print(f"Warning: Failed to parse {json_file}: {e}")
            continue
    
    return all_annotations


def load_test_dataset(test_dir: str) -> List[Dict]:
    all_test_data = []
    
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    
    json_files = [f for f in os.listdir(test_dir) if f.endswith('.json')]
    
    for json_file in json_files:
        json_path = os.path.join(test_dir, json_file)
        try:
            test_data = parse_test_json(json_path)
            test_data['json_file'] = json_file
            all_test_data.append(test_data)
        except Exception as e:
            print(f"Warning: Failed to parse {json_file}: {e}")
            continue
    
    return all_test_data


def build_training_pairs(annotations: List[Dict]) -> List[Tuple[ObjectData, str, int]]:
    pairs = []
    
    for ann in annotations:
        description = ann['description']
        matched_objects = set(id(obj) for obj in ann['objects'])
        
        for obj in ann['objects']:
            pairs.append((obj, description, 1))
    
    return pairs

