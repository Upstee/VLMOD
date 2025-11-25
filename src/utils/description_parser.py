import re
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class DescriptionConstraints:
    height_range: Optional[Tuple[float, float]] = None
    width_range: Optional[Tuple[float, float]] = None
    length_range: Optional[Tuple[float, float]] = None
    distance_range: Optional[Tuple[float, float]] = None
    category: Optional[str] = None
    color: Optional[str] = None
    occlusion: Optional[bool] = None
    position: Optional[List[str]] = None
    facing_direction: Optional[str] = None
    
    def has_numeric_constraint(self) -> bool:
        return any([
            self.height_range is not None,
            self.width_range is not None,
            self.length_range is not None,
            self.distance_range is not None
        ])
    
    def has_categorical_constraint(self) -> bool:
        return any([
            self.category is not None,
            self.color is not None,
            self.occlusion is not None
        ])
    
    def has_spatial_constraint(self) -> bool:
        return any([
            self.position is not None,
            self.facing_direction is not None
        ])


def extract_numeric_range(text: str, attribute: str) -> Optional[Tuple[float, float]]:
    patterns = [
        rf"{attribute}\s+ranging\s+from\s+approximately\s+([\d.]+)\s+to\s+([\d.]+)\s+meters?",
        rf"approximately\s+([\d.]+)\s+to\s+([\d.]+)\s+meters?\s+in\s+{attribute}",
        rf"have\s+a\s+{attribute}\s+of\s+approximately\s+([\d.]+)\s+to\s+([\d.]+)\s+meters?",
        rf"{attribute}\s+of\s+approximately\s+([\d.]+)\s+to\s+([\d.]+)\s+meters?",
        rf"{attribute}\s+ranging\s+from\s+([\d.]+)\s+to\s+([\d.]+)\s+meters?",
    ]
    
    text_lower = text.lower()
    
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            try:
                min_val = float(match.group(1))
                max_val = float(match.group(2))
                return (min_val, max_val)
            except ValueError:
                continue
    
    return None


def extract_category(text: str) -> Optional[str]:
    text_lower = text.lower()
    
    if 'truck' in text_lower and 'identified as trucks' in text_lower:
        return 'truck'
    elif 'car' in text_lower and ('identified as cars' in text_lower or 'are cars' in text_lower):
        return 'car'
    elif 'vehicle' in text_lower:
        return 'vehicle'
    
    return None


def extract_color(text: str) -> Optional[str]:
    text_lower = text.lower()
    
    colors = [
        'black', 'white', 'red', 'blue', 'green', 'yellow', 'orange',
        'yellow-orange', 'silver', 'grey', 'gray', 'silver-grey',
        'brown', 'pink', 'purple'
    ]
    
    for color in colors:
        if color in text_lower:
            if 'appearance' in text_lower or 'appear' in text_lower:
                return color
            elif f'{color} ' in text_lower or f' {color}' in text_lower:
                return color
    
    return None


def extract_occlusion(text: str) -> Optional[bool]:
    text_lower = text.lower()
    
    if 'not occluded' in text_lower or 'no occluded' in text_lower:
        return True
    elif 'occluded' in text_lower:
        return False
    
    return None


def extract_position(text: str) -> Optional[List[str]]:
    text_lower = text.lower()
    positions = []
    
    if 'top' in text_lower:
        positions.append('top')
    if 'bottom' in text_lower:
        positions.append('bottom')
    if 'left' in text_lower:
        positions.append('left')
    if 'right' in text_lower:
        positions.append('right')
    
    if 'top right' in text_lower:
        positions = ['top', 'right']
    elif 'top left' in text_lower:
        positions = ['top', 'left']
    elif 'bottom right' in text_lower:
        positions = ['bottom', 'right']
    elif 'bottom left' in text_lower:
        positions = ['bottom', 'left']
    
    location_keywords = ['located', 'place', 'position', 'at the']
    has_location_context = any(kw in text_lower for kw in location_keywords)
    
    if positions and has_location_context:
        return positions
    
    return None


def extract_facing_direction(text: str) -> Optional[str]:
    text_lower = text.lower()
    
    if 'facing me' in text_lower or 'facing towards me' in text_lower:
        return 'facing_me'
    elif 'facing away from me' in text_lower or 'facing away' in text_lower:
        return 'facing_away'
    elif 'facing sideways' in text_lower or 'facing sideways towards me' in text_lower:
        return 'facing_sideways'
    
    return None


def extract_distance_range(text: str) -> Optional[Tuple[float, float]]:
    text_lower = text.lower()
    
    patterns = [
        r"within\s+approximately\s+([\d.]+)\s+meters?",
        r"approximately\s+within\s+([\d.]+)\s+meters?",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            try:
                max_dist = float(match.group(1))
                return (0.0, max_dist)
            except ValueError:
                continue
    
    return None


def parse_description(description: str) -> DescriptionConstraints:
    constraints = DescriptionConstraints()
    
    constraints.height_range = extract_numeric_range(description, 'height')
    constraints.width_range = extract_numeric_range(description, 'width')
    constraints.length_range = extract_numeric_range(description, 'length')
    constraints.distance_range = extract_distance_range(description)
    
    constraints.category = extract_category(description)
    constraints.color = extract_color(description)
    constraints.occlusion = extract_occlusion(description)
    
    constraints.position = extract_position(description)
    constraints.facing_direction = extract_facing_direction(description)
    
    return constraints

