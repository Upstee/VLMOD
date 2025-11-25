import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import json

from src.data.parser import load_training_dataset, parse_training_json, ObjectData, parse_object_string
from src.models.text_encoder import CLIPTextEncoder
from src.models.object_encoder import ObjectEncoder
from src.models.rule_matcher import RuleMatcher
from src.models.neural_matcher import NeuralMatcher, HybridMatcher
from src.utils.metrics import calculate_metrics_from_scores
from src.utils.description_parser import parse_description


class MatchingDataset(Dataset):
    def __init__(
        self,
        annotations: list,
        text_encoder: CLIPTextEncoder,
        object_encoder: ObjectEncoder,
        rule_matcher: RuleMatcher,
        image_dir: str
    ):
        self.annotations = annotations
        self.text_encoder = text_encoder
        self.object_encoder = object_encoder
        self.rule_matcher = rule_matcher
        self.image_dir = image_dir
        
        self.pairs = []
        self._build_pairs()
        
        print("\nPre-computing features...")
        self._precompute_features()
    
    def _build_pairs(self):
        print("Building training pairs...")
        
        annotations_by_file = {}
        for ann in self.annotations:
            source_file = ann.get('source_file', '')
            if source_file not in annotations_by_file:
                annotations_by_file[source_file] = []
            annotations_by_file[source_file].append(ann)
        
        files_processed = 0
        files_skipped = 0
        
        for source_file, file_annotations in tqdm(annotations_by_file.items()):
            image_path = None
            
            for ann in file_annotations:
                if 'image_file_name' in ann and ann['image_file_name']:
                    candidate = os.path.join(self.image_dir, ann['image_file_name'])
                    if os.path.exists(candidate):
                        image_path = candidate
                        break
            
            if not image_path:
                base_name = source_file.replace('.json', '')
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    candidate = os.path.join(self.image_dir, base_name + ext)
                    if os.path.exists(candidate):
                        image_path = candidate
                        break
            
            if not image_path:
                candidate = os.path.join(self.image_dir, source_file)
                if os.path.exists(candidate):
                    image_path = candidate
            
            if not image_path:
                files_skipped += 1
                continue
            
            files_processed += 1
            
            try:
                from PIL import Image
                img = Image.open(image_path)
                image_width, image_height = img.size
            except Exception:
                image_width, image_height = None, None
            
            for ann in file_annotations:
                description = ann['description']
                matched_objects = ann['objects']
                ann_id = ann.get('ann_id', -1)
                
                for obj in matched_objects:
                    self.pairs.append({
                        'object': obj,
                        'description': description,
                        'label': 1,
                        'image_path': image_path,
                        'image_width': image_width,
                        'image_height': image_height
                    })
                
                negative_count = 0
                max_negatives = len(matched_objects) * 2
                
                for other_ann in file_annotations:
                    if other_ann.get('ann_id', -1) != ann_id and negative_count < max_negatives:
                        for obj in other_ann['objects']:
                            if negative_count >= max_negatives:
                                break
                            
                            constraints = parse_description(description)
                            rule_result = self.rule_matcher.match(
                                obj,
                                constraints,
                                image_width,
                                image_height
                            )
                            if not rule_result.hard_match:
                                self.pairs.append({
                                    'object': obj,
                                    'description': description,
                                    'label': 0,
                                    'image_path': image_path,
                                    'image_width': image_width,
                                    'image_height': image_height
                                })
                                negative_count += 1
                    
                    if negative_count >= max_negatives:
                        break
        
        total_pairs = len(self.pairs)
        positive_pairs = sum(1 for p in self.pairs if p.get('label') == 1)
        negative_pairs = sum(1 for p in self.pairs if p.get('label') == 0)
        print(f"\nDataset statistics:")
        print(f"  Files processed: {files_processed}")
        print(f"  Files skipped (no image): {files_skipped}")
        print(f"  Total pairs: {total_pairs}")
        print(f"  Positive pairs: {positive_pairs}")
        print(f"  Negative pairs: {negative_pairs}")
        
        if total_pairs == 0:
            print(f"\nWARNING: No pairs created! Check image directory: {self.image_dir}")
            print(f"  Make sure images exist and paths are correct.")
    
    def _precompute_features(self):
        unique_descriptions = list(set(pair['description'] for pair in self.pairs))
        print(f"  Found {len(unique_descriptions)} unique descriptions")
        
        print("  Encoding text features...")
        self.text_features_cache = {}
        batch_size = 32
        for i in tqdm(range(0, len(unique_descriptions), batch_size), desc="    Text encoding"):
            batch = unique_descriptions[i:i+batch_size]
            features = self.text_encoder.encode(batch)
            for desc, feat in zip(batch, features):
                self.text_features_cache[desc] = feat.cpu()
        
        print("  Encoding visual features...")
        objects_by_image = {}
        pair_indices_by_image = {}
        for idx, pair in enumerate(self.pairs):
            img_path = pair['image_path']
            if img_path not in objects_by_image:
                objects_by_image[img_path] = []
                pair_indices_by_image[img_path] = []
            objects_by_image[img_path].append(pair['object'])
            pair_indices_by_image[img_path].append(idx)
        
        self.visual_features_cache = {}
        for img_path, objects in tqdm(objects_by_image.items(), desc="    Visual encoding"):
            struct_feat, visual_feat = self.object_encoder.encode(
                objects, img_path
            )
            for i, pair_idx in enumerate(pair_indices_by_image[img_path]):
                self.visual_features_cache[pair_idx] = (
                    struct_feat[i].cpu(),
                    visual_feat[i].cpu()
                )
        
        print("  Pre-computing rule features...")
        self.rule_features_cache = {}
        for idx, pair in enumerate(tqdm(self.pairs, desc="    Rule matching")):
            constraints = parse_description(pair['description'])
            rule_result = self.rule_matcher.match(
                pair['object'],
                constraints,
                pair.get('image_width'),
                pair.get('image_height')
            )
            self.rule_features_cache[idx] = torch.tensor([
                float(rule_result.hard_match),
                rule_result.soft_score
            ], dtype=torch.float32)
        
        print("  Feature pre-computation completed!")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        text_feat = self.text_features_cache[pair['description']]
        struct_feat, visual_feat = self.visual_features_cache[idx]
        rule_feat = self.rule_features_cache[idx]
        label = torch.tensor(pair['label'], dtype=torch.float32)
        
        return {
            'text_feat': text_feat.float(),
            'struct_feat': struct_feat.float(),
            'visual_feat': visual_feat.float(),
            'rule_feat': rule_feat,
            'label': label
        }


def train_epoch(
    model: NeuralMatcher,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        text_feat = batch['text_feat'].to(device).float()
        struct_feat = batch['struct_feat'].to(device).float()
        visual_feat = batch['visual_feat'].to(device).float()
        rule_feat = batch['rule_feat'].to(device).float()
        labels = batch['label'].to(device).unsqueeze(1).float()
        
        optimizer.zero_grad()
        outputs = model(text_feat, struct_feat, visual_feat, rule_feat)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def validate(
    model: NeuralMatcher,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5
) -> dict:
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            text_feat = batch['text_feat'].to(device).float()
            struct_feat = batch['struct_feat'].to(device).float()
            visual_feat = batch['visual_feat'].to(device).float()
            rule_feat = batch['rule_feat'].to(device).float()
            labels = batch['label'].to(device).unsqueeze(1).float()
            
            outputs = model(text_feat, struct_feat, visual_feat, rule_feat)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            predictions = (outputs >= threshold).long()
            all_predictions.append(predictions.cpu())
            all_targets.append(labels.long().cpu())
    
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics_from_scores(
        all_predictions.float(),
        all_targets.float(),
        threshold=0.5
    )
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics


def main():
    train_json_dir = 'MonoMulti3D/train'
    train_image_dir = 'img/train'
    batch_size = 32
    num_epochs = 10
    learning_rate = 1e-4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_save_path = 'checkpoints/best_model.pth'
    
    print(f"Using device: {device}")
    
    os.makedirs('checkpoints', exist_ok=True)
    
    print("Loading training data...")
    annotations = load_training_dataset(train_json_dir)
    print(f"Loaded {len(annotations)} annotations")
    
    print("Initializing encoders...")
    text_encoder = CLIPTextEncoder()
    object_encoder = ObjectEncoder(image_dir=train_image_dir, use_visual=True)
    rule_matcher = RuleMatcher()
    
    print("Creating dataset...")
    dataset = MatchingDataset(
        annotations,
        text_encoder,
        object_encoder,
        rule_matcher,
        train_image_dir
    )
    print(f"Dataset size: {len(dataset)}")
    
    pairs_by_file = {}
    for i, pair in enumerate(dataset.pairs):
        image_path = pair['image_path']
        image_file = os.path.basename(image_path)
        source_file = image_file
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            if source_file.endswith(ext):
                source_file = source_file[:-len(ext)]
                break
        source_file = source_file + '.json'
        if source_file not in pairs_by_file:
            pairs_by_file[source_file] = []
        pairs_by_file[source_file].append(i)
    
    file_list = list(pairs_by_file.keys())
    np.random.seed(42)
    np.random.shuffle(file_list)
    train_file_count = int(0.8 * len(file_list))
    train_files = set(file_list[:train_file_count])
    val_files = set(file_list[train_file_count:])
    
    train_indices = []
    val_indices = []
    for source_file, indices in pairs_by_file.items():
        if source_file in train_files:
            train_indices.extend(indices)
        else:
            val_indices.extend(indices)
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    print(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")
    print(f"Train files: {len(train_files)}, Val files: {len(val_files)}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    print("Initializing model...")
    model = NeuralMatcher(
        text_feature_dim=text_encoder.get_feature_dim(),
        structured_feature_dim=object_encoder.get_structured_feature_dim(),
        visual_feature_dim=object_encoder.get_visual_feature_dim(),
        use_kan=True
    ).to(device)
    
    model = model.float()
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_f1 = 0.0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")
        
        val_metrics = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_metrics['loss']:.4f}")
        print(f"Val Precision: {val_metrics['precision']:.4f}")
        print(f"Val Recall: {val_metrics['recall']:.4f}")
        print(f"Val F1: {val_metrics['f1']:.4f}")
        print(f"Val TP: {val_metrics['tp']}, FP: {val_metrics['fp']}, FN: {val_metrics['fn']}")
        
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'f1': best_f1,
                'metrics': val_metrics
            }, model_save_path)
            print(f"Saved best model with F1: {best_f1:.4f}")
    
    print(f"\nTraining completed! Best F1: {best_f1:.4f}")


if __name__ == '__main__':
    main()

