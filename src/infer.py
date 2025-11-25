import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
import numpy as np
from tqdm import tqdm
from PIL import Image

from src.data.parser import load_test_dataset, parse_test_json
from src.models.text_encoder import CLIPTextEncoder
from src.models.object_encoder import ObjectEncoder
from src.models.rule_matcher import RuleMatcher
from typing import Optional
from src.models.neural_matcher import NeuralMatcher, HybridMatcher


def load_model(model_path: str, device: torch.device) -> NeuralMatcher:
    text_encoder = CLIPTextEncoder()
    object_encoder = ObjectEncoder(use_visual=True)
    
    model = NeuralMatcher(
        text_feature_dim=text_encoder.get_feature_dim(),
        structured_feature_dim=object_encoder.get_structured_feature_dim(),
        visual_feature_dim=object_encoder.get_visual_feature_dim(),
        use_kan=True
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def get_image_size(image_path: str) -> tuple:
    try:
        image = Image.open(image_path)
        return image.size
    except Exception:
        return None, None


def infer_single_file(
    test_data: dict,
    text_encoder: CLIPTextEncoder,
    object_encoder: ObjectEncoder,
    rule_matcher: RuleMatcher,
    neural_matcher: Optional[NeuralMatcher],
    image_dir: str,
    device: torch.device,
    threshold: float = 0.5
) -> list:
    descriptions = test_data['descriptions']
    objects = test_data['objects']
    json_file = test_data.get('json_file', '')
    
    image_file = json_file.replace('.json', '.jpg')
    image_path = os.path.join(image_dir, image_file)
    
    if not os.path.exists(image_path):
        image_file_alt = json_file.replace('.json', '.png')
        image_path_alt = os.path.join(image_dir, image_file_alt)
        if os.path.exists(image_path_alt):
            image_path = image_path_alt
        else:
            image_path_alt2 = os.path.join(image_dir, json_file.replace('.json', ''))
            if os.path.exists(image_path_alt2):
                image_path = image_path_alt2
            else:
                base_name = json_file.replace('.json', '')
                for ext in ['.jpg', '.jpeg', '.png']:
                    candidate = os.path.join(image_dir, base_name + ext)
                    if os.path.exists(candidate):
                        image_path = candidate
                        break
    
    image_width, image_height = get_image_size(image_path)
    
    if not os.path.exists(image_path):
        print(f"Warning: Image not found for {json_file}, using default size")
        image_width, image_height = 2000, 2000
    
    hybrid_matcher = HybridMatcher(
        text_encoder=text_encoder,
        object_encoder=object_encoder,
        rule_matcher=rule_matcher,
        neural_matcher=neural_matcher,
        use_rule_hard_constraint=True
    )
    
    scores = hybrid_matcher.match(
        objects,
        descriptions,
        image_path,
        image_width,
        image_height
    )
    
    predictions = (scores >= threshold).long().cpu().numpy()
    
    results = []
    for i in range(len(objects)):
        obj_results = [int(predictions[i, j]) for j in range(3)]
        results.append(obj_results)
    
    return results


def main():
    test_json_dir = 'MonoMulti3D/test'
    test_image_dir = 'img/test'
    model_path = 'checkpoints/best_model.pth'
    output_dir = 'result'
    threshold = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading test data...")
    test_dataset = load_test_dataset(test_json_dir)
    print(f"Loaded {len(test_dataset)} test files")
    
    print("Initializing encoders...")
    text_encoder = CLIPTextEncoder()
    object_encoder = ObjectEncoder(image_dir=test_image_dir, use_visual=True)
    rule_matcher = RuleMatcher()
    
    neural_matcher = None
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        neural_matcher = load_model(model_path, device)
    else:
        print("No trained model found, using rule-based matching only")
    
    print("Processing test files...")
    all_results = {}
    
    for test_data in tqdm(test_dataset):
        json_file = test_data.get('json_file', '')
        
        try:
            results = infer_single_file(
                test_data,
                text_encoder,
                object_encoder,
                rule_matcher,
                neural_matcher,
                test_image_dir,
                device,
                threshold
            )
            
            output_file = json_file.replace('.json', '.txt')
            output_path = os.path.join(output_dir, output_file)
            
            with open(output_path, 'w') as f:
                for result in results:
                    f.write(f"{result[0]} {result[1]} {result[2]}\n")
            
            all_results[json_file] = results
            
        except Exception as e:
            print(f"Error processing {json_file}: {e}")
            output_file = json_file.replace('.json', '.txt')
            output_path = os.path.join(output_dir, output_file)
            with open(output_path, 'w') as f:
                for _ in range(len(test_data['objects'])):
                    f.write("0 0 0\n")
    
    print(f"\nInference completed! Results saved to {output_dir}")
    print(f"Processed {len(all_results)} files")


if __name__ == '__main__':
    main()

