import torch
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from src.data.parser import ObjectData
from src.utils.description_parser import DescriptionConstraints


@dataclass
class RuleMatchResult:
    hard_match: bool
    soft_score: float
    failed_constraints: list
    
    @property
    def total_score(self) -> float:
        if not self.hard_match:
            return 0.0
        return self.soft_score


class RuleMatcher:
    def __init__(
        self,
        numeric_tolerance: float = 0.1,
        position_threshold: float = 0.3
    ):
        self.numeric_tolerance = numeric_tolerance
        self.position_threshold = position_threshold
    
    def check_numeric_constraint(
        self,
        value: float,
        range_constraint: Optional[Tuple[float, float]],
        tolerance: Optional[float] = None
    ) -> bool:
        if range_constraint is None:
            return True
        
        min_val, max_val = range_constraint
        
        if tolerance is None:
            tolerance = self.numeric_tolerance
        
        range_size = max_val - min_val
        adjusted_min = min_val - range_size * tolerance
        adjusted_max = max_val + range_size * tolerance
        
        return adjusted_min <= value <= adjusted_max
    
    def check_category_constraint(
        self,
        obj_category: str,
        constraint_category: Optional[str]
    ) -> bool:
        if constraint_category is None:
            return True
        
        obj_category_lower = obj_category.lower()
        constraint_lower = constraint_category.lower()
        
        if constraint_lower == 'vehicle':
            return obj_category_lower in ['car', 'truck', 'bus', 'van']
        
        return obj_category_lower == constraint_lower
    
    def check_color_constraint(
        self,
        obj_color: str,
        constraint_color: Optional[str]
    ) -> bool:
        if constraint_color is None:
            return True
        
        obj_color_lower = obj_color.lower()
        constraint_lower = constraint_color.lower()
        
        return constraint_lower in obj_color_lower or obj_color_lower in constraint_lower
    
    def check_occlusion_constraint(
        self,
        obj: ObjectData,
        constraint_occlusion: Optional[bool]
    ) -> bool:
        if constraint_occlusion is None:
            return True
        
        obj_not_occluded = not obj.is_occluded
        return obj_not_occluded == constraint_occlusion
    
    def check_position_constraint(
        self,
        obj: ObjectData,
        constraint_position: Optional[list],
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> Tuple[bool, float]:
        if constraint_position is None:
            return True, 1.0
        
        if image_width is None or image_height is None:
            image_width = 2000
            image_height = 2000
        
        bbox_center = obj.bbox_center
        center_x_norm = bbox_center[0] / image_width
        center_y_norm = bbox_center[1] / image_height
        
        match = True
        score = 1.0
        for pos in constraint_position:
            pos_lower = pos.lower()
            
            if pos_lower == 'top':
                if center_y_norm > 0.5:
                    match = False
                    score *= 0.5
            elif pos_lower == 'bottom':
                if center_y_norm < 0.5:
                    match = False
                    score *= 0.5
            elif pos_lower == 'left':
                if center_x_norm > 0.5:
                    match = False
                    score *= 0.5
            elif pos_lower == 'right':
                if center_x_norm < 0.5:
                    match = False
                    score *= 0.5
        
        return match, score
    
    def check_facing_direction_constraint(
        self,
        obj: ObjectData,
        constraint_direction: Optional[str]
    ) -> Tuple[bool, float]:
        if constraint_direction is None:
            return True, 1.0
        
        rotation = obj.rotation
        
        match = False
        score = 0.0
        
        if constraint_direction == 'facing_me':
            if abs(rotation) < 0.5 or abs(rotation - 2 * np.pi) < 0.5:
                match = True
                score = 1.0 - abs(rotation) / np.pi
        elif constraint_direction == 'facing_away':
            if abs(rotation - np.pi) < 1.0 or abs(rotation + np.pi) < 1.0:
                match = True
                score = 1.0 - abs(abs(rotation) - np.pi) / np.pi
        elif constraint_direction == 'facing_sideways':
            if abs(abs(rotation) - np.pi / 2) < 1.0:
                match = True
                score = 1.0 - abs(abs(rotation) - np.pi / 2) / (np.pi / 2)
        
        return match, max(0.0, min(1.0, score))
    
    def match(
        self,
        obj: ObjectData,
        constraints: DescriptionConstraints,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> RuleMatchResult:
        failed_constraints = []
        soft_scores = []
        if constraints.height_range is not None:
            if not self.check_numeric_constraint(obj.height, constraints.height_range):
                failed_constraints.append('height')
        
        if constraints.width_range is not None:
            if not self.check_numeric_constraint(obj.width, constraints.width_range):
                failed_constraints.append('width')
        
        if constraints.length_range is not None:
            if not self.check_numeric_constraint(obj.length, constraints.length_range):
                failed_constraints.append('length')
        
        if constraints.distance_range is not None:
            distance = np.sqrt(sum(x**2 for x in obj.position_3d))
            if not self.check_numeric_constraint(distance, constraints.distance_range):
                failed_constraints.append('distance')
        
        if not self.check_category_constraint(obj.category, constraints.category):
            failed_constraints.append('category')
        
        if not self.check_color_constraint(obj.color, constraints.color):
            failed_constraints.append('color')
        
        if not self.check_occlusion_constraint(obj, constraints.occlusion):
            failed_constraints.append('occlusion')
        
        if constraints.position is not None:
            pos_match, pos_score = self.check_position_constraint(
                obj, constraints.position, image_width, image_height
            )
            soft_scores.append(pos_score)
            if not pos_match:
                failed_constraints.append('position')
        
        if constraints.facing_direction is not None:
            dir_match, dir_score = self.check_facing_direction_constraint(
                obj, constraints.facing_direction
            )
            soft_scores.append(dir_score)
            if not dir_match:
                failed_constraints.append('facing_direction')
        
        hard_match = len(failed_constraints) == 0
        
        if not hard_match:
            soft_score = 0.0
        else:
            soft_score = np.mean(soft_scores) if soft_scores else 1.0
        
        return RuleMatchResult(
            hard_match=hard_match,
            soft_score=soft_score,
            failed_constraints=failed_constraints
        )

