import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from libs import KAN

from typing import Optional
from src.models.text_encoder import CLIPTextEncoder
from src.models.object_encoder import ObjectEncoder
from src.models.rule_matcher import RuleMatcher, RuleMatchResult
from src.utils.description_parser import DescriptionConstraints, parse_description
from src.data.parser import ObjectData


class NeuralMatcher(nn.Module):
    def __init__(
        self,
        text_feature_dim: int = 512,
        structured_feature_dim: int = 50,
        visual_feature_dim: int = 512,
        rule_feature_dim: int = 2,
        hidden_dims: list = [256, 128, 64],
        use_kan: bool = True,
        kan_grid_size: int = 5
    ):
        super(NeuralMatcher, self).__init__()
        
        self.text_feature_dim = text_feature_dim
        self.structured_feature_dim = structured_feature_dim
        self.visual_feature_dim = visual_feature_dim
        self.rule_feature_dim = rule_feature_dim
        self.use_kan = use_kan
        
        input_dim = text_feature_dim + structured_feature_dim + visual_feature_dim + rule_feature_dim
        
        if use_kan:
            layers = [input_dim] + hidden_dims + [1]
            self.matching_net = KAN(
                layers_hidden=layers,
                grid_size=kan_grid_size,
                spline_order=3
            )
        else:
            layers = []
            dims = [input_dim] + hidden_dims
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.2))
            layers.append(nn.Linear(hidden_dims[-1], 1))
            layers.append(nn.Sigmoid())
            self.matching_net = nn.Sequential(*layers)
    
    def forward(
        self,
        text_features: torch.Tensor,
        structured_features: torch.Tensor,
        visual_features: torch.Tensor,
        rule_features: torch.Tensor
    ) -> torch.Tensor:
        combined_features = torch.cat([
            text_features,
            structured_features,
            visual_features,
            rule_features
        ], dim=-1)
        
        if self.use_kan:
            output = self.matching_net(combined_features)
            output = torch.sigmoid(output)
        else:
            output = self.matching_net(combined_features)
        
        return output


class HybridMatcher:
    def __init__(
        self,
        text_encoder: CLIPTextEncoder,
        object_encoder: ObjectEncoder,
        rule_matcher: RuleMatcher,
        neural_matcher: Optional[NeuralMatcher] = None,
        rule_threshold: float = 0.5,
        use_rule_hard_constraint: bool = True
    ):
        self.text_encoder = text_encoder
        self.object_encoder = object_encoder
        self.rule_matcher = rule_matcher
        self.neural_matcher = neural_matcher
        self.rule_threshold = rule_threshold
        self.use_rule_hard_constraint = use_rule_hard_constraint
    
    def match(
        self,
        objects: list,
        descriptions: list,
        image_path: Optional[str] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> torch.Tensor:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        text_features = self.text_encoder.encode(descriptions).to(device)
        
        structured_features, visual_features = self.object_encoder.encode(
            objects, image_path, image_width, image_height
        )
        structured_features = structured_features.to(device)
        visual_features = visual_features.to(device)
        
        constraints_list = [parse_description(desc) for desc in descriptions]
        
        rule_scores = []
        rule_hard_matches = []
        
        for obj in objects:
            obj_rule_scores = []
            obj_hard_matches = []
            
            for constraints in constraints_list:
                rule_result = self.rule_matcher.match(
                    obj, constraints, image_width, image_height
                )
                obj_rule_scores.append(rule_result.total_score)
                obj_hard_matches.append(rule_result.hard_match)
            
            rule_scores.append(obj_rule_scores)
            rule_hard_matches.append(obj_hard_matches)
        
        rule_scores = torch.tensor(rule_scores, device=device)
        rule_hard_matches = torch.tensor(rule_hard_matches, device=device, dtype=torch.bool)
        
        if self.neural_matcher is not None:
            num_objects = len(objects)
            num_descriptions = len(descriptions)
            
            neural_scores = []
            
            for i, obj in enumerate(objects):
                obj_scores = []
                for j, desc in enumerate(descriptions):
                    text_feat = text_features[j:j+1]
                    struct_feat = structured_features[i:i+1]
                    visual_feat = visual_features[i:i+1]
                    
                    rule_score = rule_scores[i, j].item()
                    hard_match = rule_hard_matches[i, j].item()
                    rule_feat = torch.tensor([[float(hard_match), rule_score]], device=device)
                    
                    with torch.no_grad():
                        neural_score = self.neural_matcher(
                            text_feat, struct_feat, visual_feat, rule_feat
                        )
                    obj_scores.append(neural_score.item())
                
                neural_scores.append(obj_scores)
            
            neural_scores = torch.tensor(neural_scores, device=device)
            
            if self.use_rule_hard_constraint:
                neural_scores = neural_scores * rule_hard_matches.float()
            
            final_scores = 0.3 * rule_scores + 0.7 * neural_scores
        else:
            final_scores = rule_scores
            if self.use_rule_hard_constraint:
                final_scores = final_scores * rule_hard_matches.float()
        
        return final_scores
    
    def predict_binary(
        self,
        objects: list,
        descriptions: list,
        image_path: Optional[str] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        threshold: float = 0.5
    ) -> torch.Tensor:
        scores = self.match(objects, descriptions, image_path, image_width, image_height)
        return (scores >= threshold).long()

