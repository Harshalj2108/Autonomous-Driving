import cv2
import csv
import numpy as np
import math
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Deque
from ultralytics import YOLO
import logging
from pathlib import Path
import json
from datetime import datetime
from enum import Enum
import threading
from queue import Queue
import shutil
import os
import math
import torch

# Configure advanced logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('turn_prediction.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# GPU Configuration
def setup_gpu():
    """Setup GPU configuration for optimal performance"""
    if torch.cuda.is_available():
        device = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU Available: {device} ({gpu_memory:.1f}GB)")
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
        return 'cuda'
    else:
        logger.info("GPU not available, using CPU")
        return 'cpu'

# Initialize GPU
DEVICE = setup_gpu()

class MovementDirection(Enum):
    """Enumeration for movement directions"""
    LEFT = "Left"
    RIGHT = "Right"
    UP = "Up"
    DOWN = "Down"
    UP_LEFT = "Up-Left"
    UP_RIGHT = "Up-Right"
    DOWN_LEFT = "Down-Left"
    DOWN_RIGHT = "Down-Right"
    STATIONARY = "Stationary"
    UNKNOWN = "Unknown"

class TurnDirection(Enum):
    """Enumeration for turn classifications based on angle thresholds"""
    STRAIGHT = "Straight"
    LEFT_TURN = "Left Turn"
    RIGHT_TURN = "Right Turn"
    U_TURN = "U-Turn"
    STATIONARY = "Stationary"
    UNKNOWN = "Unknown"

class VehicleType(Enum):
    """Enumeration for vehicle classifications"""
    CAR = "car"
    TRUCK = "truck"
    BUS = "bus"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"
    UNKNOWN = "unknown"

@dataclass
class TrajectoryPoint:
    """Store trajectory point with timestamp and enhanced analysis"""
    position: Tuple[int, int]
    timestamp: float
    velocity: float = 0.0
    acceleration: float = 0.0
    angle: float = 0.0
    frame_id: int = 0

@dataclass
class TurnAnalysis:
    """Analysis results for vehicle turn detection"""
    turn_direction: TurnDirection
    angle_change: float
    confidence: float
    start_frame: int
    end_frame: int
    trajectory_length: int

@dataclass
class DetectionInfo:
    """Enhanced detection information with turn classification"""
    frame_id: int
    vehicle_id: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    confidence: float
    class_name: str
    direction: str
    velocity: float
    turn_direction: TurnDirection = TurnDirection.UNKNOWN
    angle_change: float = 0.0

class VehicleTracker:
    """Advanced vehicle tracking with grid-based turn detection"""
    
    def __init__(self, max_history: int = 30, min_movement_threshold: int = 5, frame_width: int = 640, frame_height: int = 480):
        # Enhanced tracking parameters
        self.max_history = max_history  # Store 30 frames for better trajectory analysis
        self.min_movement_threshold = min_movement_threshold
        self.track_history = defaultdict(lambda: deque(maxlen=max_history))
        self.track_ids = defaultdict(int)
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.center_x = frame_width // 2
        self.center_y = frame_height // 2
        
        # Turn detection parameters (as per your specifications)
        self.angle_thresholds = {
            'straight': 10,      # ±10 degrees for straight
            'left_turn': 25,     # 10-25 degrees for left turn  
            'right_turn': 25,    # 10-25 degrees for right turn
            'u_turn': 150        # >150 degrees for U-turn
        }
        
        self.min_turn_frames = 5  # Minimum frames to confirm a turn
        self.trajectory_smoothing = True  # Enable Kalman-like smoothing
        
        # Vehicle tracking with unique IDs
        self.next_vehicle_id = 1
        self.vehicle_tracks = {}  # Store detailed vehicle information
        
        # Grid-based tracking system with ultra-fine square cells
        # Calculate grid size to create square cells, then subdivide by 8
        base_cell_size = 16  # base pixels per cell
        subdivision_factor = 4  # subdivide each cell into 8 more
        self.desired_cell_size = base_cell_size / subdivision_factor  # 2 pixels per cell
        self.grid_cols = max(1, int(frame_width / self.desired_cell_size))
        self.grid_rows = max(1, int(frame_height / self.desired_cell_size))
        self.grid_boxes = self._create_grid_system()
        self.vehicle_grid_history = defaultdict(lambda: deque(maxlen=max_history))
        
        # Grid transition patterns for turn detection
        self.turn_patterns = self._define_turn_patterns()
        
    def _create_grid_system(self):
        """Create a comprehensive grid system for turn tracking"""
        grid_boxes = []
        
        # Calculate grid cell dimensions
        cell_width = self.frame_width / self.grid_cols
        cell_height = self.frame_height / self.grid_rows
        
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                # Calculate cell boundaries
                x1 = int(col * cell_width)
                y1 = int(row * cell_height)
                x2 = int((col + 1) * cell_width)
                y2 = int((row + 1) * cell_height)
                
                # Create grid cell info
                grid_cell = {
                    'id': f"grid_{row}_{col}",
                    'row': row,
                    'col': col,
                    'bbox': (x1, y1, x2, y2),
                    'center': (x1 + cell_width//2, y1 + cell_height//2),
                    'neighbors': self._get_neighbors(row, col)
                }
                grid_boxes.append(grid_cell)
        
        logger.info(f"Created {len(grid_boxes)} grid cells ({self.grid_rows}x{self.grid_cols})")
        return grid_boxes
    
    def _get_neighbors(self, row: int, col: int) -> List[str]:
        """Get neighboring grid cells for a given cell"""
        neighbors = []
        
        # 8-directional neighbors
        directions = [
            (-1, -1), (-1, 0), (-1, 1),  # Top row
            (0, -1),           (0, 1),   # Middle row (excluding self)
            (1, -1),  (1, 0),  (1, 1)    # Bottom row
        ]
        
        for dr, dc in directions:
            new_row, new_col = row + dr, col + dc
            if 0 <= new_row < self.grid_rows and 0 <= new_col < self.grid_cols:
                neighbors.append(f"grid_{new_row}_{new_col}")
        
        return neighbors
    
    def _define_turn_patterns(self):
        """Define movement patterns that indicate different types of turns"""
        patterns = {
            'left_turn': [
                # Patterns where vehicle moves from right to left in sequence
                ['right', 'up_right', 'up', 'up_left', 'left'],
                ['down_right', 'right', 'up_right', 'up'],
                ['down', 'down_right', 'right', 'up_right']
            ],
            'right_turn': [
                # Patterns where vehicle moves from left to right in sequence
                ['left', 'up_left', 'up', 'up_right', 'right'],
                ['down_left', 'left', 'up_left', 'up'],
                ['down', 'down_left', 'left', 'up_left']
            ],
            'u_turn': [
                # Patterns indicating U-turn (complete reversal)
                ['up', 'up_right', 'right', 'down_right', 'down'],
                ['right', 'down_right', 'down', 'down_left', 'left'],
                ['down', 'down_left', 'left', 'up_left', 'up'],
                ['left', 'up_left', 'up', 'up_right', 'right']
            ]
        }
        return patterns
        
    def get_vehicle_grid_cell(self, center: Tuple[int, int]) -> Optional[Dict]:
        """Determine which grid cell the vehicle is currently in"""
        x, y = center
        
        # Calculate grid position
        col = min(int(x * self.grid_cols / self.frame_width), self.grid_cols - 1)
        row = min(int(y * self.grid_rows / self.frame_height), self.grid_rows - 1)
        
        # Ensure we don't go out of bounds
        col = max(0, col)
        row = max(0, row)
        
        # Find the corresponding grid cell
        for grid_cell in self.grid_boxes:
            if grid_cell['row'] == row and grid_cell['col'] == col:
                return grid_cell
        
        return None
    
    def get_grid_movement_direction(self, from_cell: Dict, to_cell: Dict) -> str:
        """Calculate movement direction between grid cells"""
        if not from_cell or not to_cell:
            return "unknown"
        
        row_diff = to_cell['row'] - from_cell['row']
        col_diff = to_cell['col'] - from_cell['col']
        
        # Determine movement direction
        if row_diff == 0 and col_diff == 0:
            return "stationary"
        elif abs(row_diff) <= 1 and abs(col_diff) <= 1:
            # Adjacent cell movement
            if row_diff == -1 and col_diff == 0:
                return "up"
            elif row_diff == -1 and col_diff == 1:
                return "up_right"
            elif row_diff == 0 and col_diff == 1:
                return "right"
            elif row_diff == 1 and col_diff == 1:
                return "down_right"
            elif row_diff == 1 and col_diff == 0:
                return "down"
            elif row_diff == 1 and col_diff == -1:
                return "down_left"
            elif row_diff == 0 and col_diff == -1:
                return "left"
            elif row_diff == -1 and col_diff == -1:
                return "up_left"
        
        # Non-adjacent movement (jumping cells)
        if abs(col_diff) > abs(row_diff):
            return "right" if col_diff > 0 else "left"
        else:
            return "down" if row_diff > 0 else "up"
    
    def analyze_grid_trajectory(self, vehicle_id: str) -> TurnAnalysis:
        """Analyze vehicle trajectory through grid cells to detect turns"""
        if vehicle_id not in self.vehicle_grid_history:
            return TurnAnalysis(
                turn_direction=TurnDirection.UNKNOWN,
                angle_change=0.0,
                confidence=0.0,
                start_frame=0,
                end_frame=0,
                trajectory_length=0
            )
        
        grid_history = list(self.vehicle_grid_history[vehicle_id])
        if len(grid_history) < 3:
            return TurnAnalysis(
                turn_direction=TurnDirection.STRAIGHT,
                angle_change=0.0,
                confidence=0.5,
                start_frame=0,
                end_frame=len(grid_history),
                trajectory_length=len(grid_history)
            )
        
        # Extract movement directions
        movement_sequence = []
        for i in range(1, len(grid_history)):
            direction = self.get_grid_movement_direction(grid_history[i-1], grid_history[i])
            movement_sequence.append(direction)
        
        # Analyze movement pattern for turn detection
        turn_direction, confidence = self._classify_grid_turn(movement_sequence)
        
        # Calculate angle change based on grid movement
        angle_change = self._calculate_grid_angle_change(grid_history)
        
        return TurnAnalysis(
            turn_direction=turn_direction,
            angle_change=angle_change,
            confidence=confidence,
            start_frame=max(0, len(grid_history) - 10),
            end_frame=len(grid_history),
            trajectory_length=len(grid_history)
        )
    
    def _classify_grid_turn(self, movement_sequence: List[str]) -> Tuple[TurnDirection, float]:
        """Classify turn based on grid movement sequence"""
        if len(movement_sequence) < 3:
            return TurnDirection.STRAIGHT, 0.5
        
        # Count directional changes
        direction_changes = 0
        last_direction = movement_sequence[0]
        
        # Analyze recent movements (last 5 moves)
        recent_moves = movement_sequence[-5:] if len(movement_sequence) >= 5 else movement_sequence
        
        # Check for turn patterns
        for pattern_type, patterns in self.turn_patterns.items():
            for pattern in patterns:
                if self._matches_pattern(recent_moves, pattern):
                    if pattern_type == 'left_turn':
                        return TurnDirection.LEFT_TURN, 0.8
                    elif pattern_type == 'right_turn':
                        return TurnDirection.RIGHT_TURN, 0.8
                    elif pattern_type == 'u_turn':
                        return TurnDirection.U_TURN, 0.9
        
        # Count consecutive same directions (indicates straight movement)
        same_direction_count = 0
        for move in recent_moves:
            if move == recent_moves[0]:
                same_direction_count += 1
        
        if same_direction_count >= len(recent_moves) * 0.8:  # 80% same direction
            return TurnDirection.STRAIGHT, 0.9
        
        # Analyze circular patterns for turns
        unique_directions = set(recent_moves)
        if len(unique_directions) >= 3:
            # Check for left turn pattern (counterclockwise)
            left_indicators = ['up', 'up_left', 'left', 'down_left', 'down']
            right_indicators = ['up', 'up_right', 'right', 'down_right', 'down']
            
            left_score = sum(1 for move in recent_moves if move in left_indicators)
            right_score = sum(1 for move in recent_moves if move in right_indicators)
            
            if left_score > right_score and left_score >= 2:
                return TurnDirection.LEFT_TURN, 0.7
            elif right_score > left_score and right_score >= 2:
                return TurnDirection.RIGHT_TURN, 0.7
        
        return TurnDirection.STRAIGHT, 0.6
    
    def _matches_pattern(self, sequence: List[str], pattern: List[str]) -> bool:
        """Check if movement sequence matches a turn pattern"""
        if len(sequence) < len(pattern):
            return False
        
        # Check if pattern appears in sequence
        for i in range(len(sequence) - len(pattern) + 1):
            match_count = 0
            for j in range(len(pattern)):
                if sequence[i + j] == pattern[j]:
                    match_count += 1
            
            # Allow some flexibility in pattern matching
            if match_count >= len(pattern) * 0.7:  # 70% match
                return True
        
        return False
    
    def _calculate_grid_angle_change(self, grid_history: List[Dict]) -> float:
        """Calculate angle change based on grid cell movements"""
        if len(grid_history) < 3:
            return 0.0
        
        angles = []
        for i in range(len(grid_history) - 1):
            from_cell = grid_history[i]
            to_cell = grid_history[i + 1]
            
            # Calculate angle between grid centers
            dx = to_cell['center'][0] - from_cell['center'][0]
            dy = to_cell['center'][1] - from_cell['center'][1]
            
            if dx != 0 or dy != 0:
                angle = math.degrees(math.atan2(dy, dx))
                angles.append(angle)
        
        if len(angles) < 2:
            return 0.0
        
        # Calculate total angle change
        total_change = 0.0
        for i in range(1, len(angles)):
            angle_diff = angles[i] - angles[i-1]
            # Normalize angle difference to [-180, 180]
            while angle_diff > 180:
                angle_diff -= 360
            while angle_diff < -180:
                angle_diff += 360
            total_change += abs(angle_diff)
        
        return total_change
        
    def update_frame_dimensions(self, width: int, height: int):
        """Update frame dimensions for perspective calculations"""
        self.frame_width = width
        self.frame_height = height
        self.center_x = width // 2
        self.center_y = height // 2
        
    def get_grid_based_direction(self, start_point: Tuple[int, int], end_point: Tuple[int, int]) -> Tuple[str, bool]:
        """
        Calculate direction using grid-based movement analysis
        Returns (direction, is_grid_tracked)
        """
        # Get grid cells for both points
        start_cell = self.get_vehicle_grid_cell(start_point)
        end_cell = self.get_vehicle_grid_cell(end_point)
        
        if not start_cell or not end_cell:
            # Fallback to basic direction calculation
            dx = end_point[0] - start_point[0]
            dy = end_point[1] - start_point[1]
            
            if abs(dx) < self.min_movement_threshold and abs(dy) < self.min_movement_threshold:
                return "Stationary", False
            elif abs(dx) > abs(dy):
                return "Right" if dx > 0 else "Left", False
            else:
                return "Down" if dy > 0 else "Up", False
        
        # Grid-based direction calculation
        direction = self.get_grid_movement_direction(start_cell, end_cell)
        
        # Convert grid directions to readable format
        direction_map = {
            "up": "Up",
            "up_right": "Up-Right",
            "right": "Right",
            "down_right": "Down-Right",
            "down": "Down",
            "down_left": "Down-Left",
            "left": "Left",
            "up_left": "Up-Left",
            "stationary": "Stationary",
            "unknown": "Unknown"
        }
        
        readable_direction = direction_map.get(direction, "Unknown")
        
        # Check if this is a significant grid transition (indicates potential turn)
        row_diff = abs(end_cell['row'] - start_cell['row'])
        col_diff = abs(end_cell['col'] - start_cell['col'])
        
        if row_diff > 1 or col_diff > 1:
            readable_direction = f"Grid-Jump-{readable_direction}"
        elif start_cell['id'] != end_cell['id']:
            readable_direction = f"Grid-{readable_direction}"
        
        return readable_direction, True
    
    def calculate_trajectory_angle(self, points: List[Tuple[int, int]]) -> float:
        """Calculate trajectory angle using vector analysis"""
        if len(points) < 2:
            return 0.0
        
        # Calculate overall movement vector
        start_point = points[0]
        end_point = points[-1]
        
        dx = end_point[0] - start_point[0]
        dy = end_point[1] - start_point[1]
        
        if dx == 0 and dy == 0:
            return 0.0
        
        # Calculate angle in degrees (-180 to 180)
        angle = math.degrees(math.atan2(dy, dx))
        return angle
    
    def calculate_angle_change(self, points: List[Tuple[int, int]]) -> float:
        """Calculate total angle change in trajectory"""
        if len(points) < 3:
            return 0.0
        
        total_angle_change = 0.0
        
        for i in range(len(points) - 2):
            # Calculate vectors for consecutive segments
            v1 = (points[i+1][0] - points[i][0], points[i+1][1] - points[i][1])
            v2 = (points[i+2][0] - points[i+1][0], points[i+2][1] - points[i+1][1])
            
            # Calculate angle between vectors
            if (v1[0]**2 + v1[1]**2) > 0 and (v2[0]**2 + v2[1]**2) > 0:
                angle1 = math.atan2(v1[1], v1[0])
                angle2 = math.atan2(v2[1], v2[0])
                
                angle_diff = angle2 - angle1
                # Normalize to -π to π
                while angle_diff > math.pi:
                    angle_diff -= 2 * math.pi
                while angle_diff < -math.pi:
                    angle_diff += 2 * math.pi
                
                total_angle_change += abs(angle_diff)
        
        return math.degrees(total_angle_change)
    
    def classify_turn_by_angle(self, points: List[Tuple[int, int]]) -> TurnAnalysis:
        """Classify turn based on angle thresholds specified in requirements"""
        if len(points) < 3:
            return TurnAnalysis(
                turn_direction=TurnDirection.UNKNOWN,
                angle_change=0.0,
                confidence=0.0,
                start_frame=0,
                end_frame=0,
                trajectory_length=len(points)
            )
        
        angle_change = self.calculate_angle_change(points)
        trajectory_angle = self.calculate_trajectory_angle(points)
        
        # Determine turn direction based on your specified thresholds
        if angle_change <= self.angle_thresholds['straight']:
            turn_direction = TurnDirection.STRAIGHT
            confidence = 1.0 - (angle_change / self.angle_thresholds['straight'])
        elif angle_change <= self.angle_thresholds['left_turn']:
            # Determine if left or right based on trajectory direction
            if trajectory_angle > 0:  # Moving counterclockwise = left turn
                turn_direction = TurnDirection.LEFT_TURN
            else:
                turn_direction = TurnDirection.RIGHT_TURN
            confidence = 0.8
        elif angle_change <= self.angle_thresholds['right_turn']:
            # Similar logic for right turns
            if trajectory_angle < 0:  # Moving clockwise = right turn
                turn_direction = TurnDirection.RIGHT_TURN
            else:
                turn_direction = TurnDirection.LEFT_TURN
            confidence = 0.7
        elif angle_change >= self.angle_thresholds['u_turn']:
            turn_direction = TurnDirection.U_TURN
            confidence = 0.9
        else:
            turn_direction = TurnDirection.UNKNOWN
            confidence = 0.3
        
        return TurnAnalysis(
            turn_direction=turn_direction,
            angle_change=angle_change,
            confidence=confidence,
            start_frame=0,  # Could track actual frame numbers
            end_frame=len(points),
            trajectory_length=len(points)
        )
    
    def update_vehicle_tracking(self, class_id: int, center: Tuple[int, int], frame_id: int) -> Tuple[str, TurnAnalysis]:
        """Enhanced tracking with grid-based vehicle ID management and turn analysis"""
        # Generate unique vehicle ID if new
        if class_id not in self.vehicle_tracks:
            vehicle_id = f"{self._get_class_name(class_id)}_{self.next_vehicle_id}"
            self.vehicle_tracks[class_id] = {
                'id': vehicle_id,
                'trajectory': deque(maxlen=self.max_history),
                'last_seen': frame_id
            }
            self.next_vehicle_id += 1
        
        # Update trajectory
        self.vehicle_tracks[class_id]['trajectory'].append(center)
        self.vehicle_tracks[class_id]['last_seen'] = frame_id
        
        # Update grid-based tracking
        current_cell = self.get_vehicle_grid_cell(center)
        if current_cell:
            vehicle_id = self.vehicle_tracks[class_id]['id']
            self.vehicle_grid_history[vehicle_id].append(current_cell)
            
            # Perform grid-based turn analysis
            turn_analysis = self.analyze_grid_trajectory(vehicle_id)
        else:
            # Fallback to angle-based analysis if grid fails
            trajectory = list(self.vehicle_tracks[class_id]['trajectory'])
            turn_analysis = self.classify_turn_by_angle(trajectory)
        
        return self.vehicle_tracks[class_id]['id'], turn_analysis
    
    def _get_class_name(self, class_id: int) -> str:
        """Get class name from ID (customize based on your YOLO classes)"""
        class_names = {0: 'car', 1: 'motorbike', 2: 'rickshaw', 3: 'truck', 4: 'bus'}
        return class_names.get(class_id, 'vehicle')
        
    def update_track(self, class_id: int, center: Tuple[int, int]) -> Tuple[str, float]:
        """Update tracking information and return direction and velocity using grid system"""
        self.track_history[class_id].append(center)
        
        if len(self.track_history[class_id]) < 2:
            return "Unknown", 0.0
            
        # Calculate direction based on recent trajectory
        recent_points = list(self.track_history[class_id])[-5:]  # Last 5 points
        
        if len(recent_points) < 2:
            return "Unknown", 0.0
            
        # Calculate average movement vector and velocity
        dx_total = dy_total = 0
        velocity_sum = 0
        
        for i in range(1, len(recent_points)):
            dx = recent_points[i][0] - recent_points[i-1][0]
            dy = recent_points[i][1] - recent_points[i-1][1]
            dx_total += dx
            dy_total += dy
            velocity_sum += np.sqrt(dx**2 + dy**2)
        
        avg_velocity = velocity_sum / (len(recent_points) - 1)
        
        # Check for stationary objects first
        if abs(dx_total) < self.min_movement_threshold and abs(dy_total) < self.min_movement_threshold:
            return "Stationary", avg_velocity
        
        # Use grid-based direction detection
        start_point = recent_points[0]
        end_point = recent_points[-1]
        direction, is_grid_tracked = self.get_grid_based_direction(start_point, end_point)
        
        return direction, avg_velocity

class TurnPredictionSystem:
    """Main system for turn prediction with enhanced features"""
    
    def __init__(self, model_path: str, input_video_path: str, output_video_path: str, 
                 csv_output_path: str, confidence_threshold: float = 0.25, device: str = 'auto'):
        self.model_path = model_path
        self.input_video_path = input_video_path
        self.output_video_path = output_video_path
        self.csv_output_path = csv_output_path
        self.confidence_threshold = confidence_threshold
        
        # GPU/CPU device selection
        if device == 'auto':
            self.device = DEVICE
        else:
            self.device = device
        
        # Initialize components
        self.model = None
        self.tracker = None  # Will be initialized after getting video dimensions
        self.frame_count = 0
        self.detection_count = 0
        
        # Video properties
        self.cap = None
        self.out = None
        self.fps = 20.0
        self.frame_width = 0
        self.frame_height = 0
        
    def initialize_model(self) -> bool:
        """Initialize YOLO model with GPU support and error handling"""
        try:
            self.model = YOLO(self.model_path)
            
            # Move model to GPU if available
            if self.device == 'cuda':
                self.model.to(self.device)
                logger.info(f"Model loaded on GPU from {self.model_path}")
            else:
                logger.info(f"Model loaded on CPU from {self.model_path}")
            
            # Warm up the model with a dummy prediction for optimal GPU performance
            if self.device == 'cuda':
                dummy_input = torch.zeros((1, 3, 640, 640)).to(self.device)
                with torch.no_grad():
                    _ = self.model(dummy_input, verbose=False)
                logger.info("GPU model warmed up successfully")
            
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def initialize_video_capture(self) -> bool:
        """Initialize video capture and writer"""
        try:
            self.cap = cv2.VideoCapture(self.input_video_path)
            if not self.cap.isOpened():
                logger.error(f"Cannot open video file: {self.input_video_path}")
                return False
                
            self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 20.0
            
            # Initialize tracker with frame dimensions
            self.tracker = VehicleTracker(frame_width=self.frame_width, frame_height=self.frame_height)
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.out = cv2.VideoWriter(self.output_video_path, fourcc, self.fps,
                                     (self.frame_width, self.frame_height))
            
            logger.info(f"Video initialized: {self.frame_width}x{self.frame_height} at {self.fps} FPS")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize video: {e}")
            return False
    
    def process_detections(self, frame: np.ndarray, results) -> List[DetectionInfo]:
        """Process YOLO detections and return detection info"""
        detections = []
        
        for r in results:
            if r.boxes is None:
                continue
                
            for box in r.boxes:
                try:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    if conf < self.confidence_threshold:
                        continue
                    
                    label = self.model.names[cls]
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    
                    # Get enhanced tracking with turn detection
                    vehicle_id, turn_analysis = self.tracker.update_vehicle_tracking(cls, center, self.frame_count)
                    direction, velocity = self.tracker.update_track(cls, center)
                    
                    detection = DetectionInfo(
                        frame_id=self.frame_count,
                        vehicle_id=vehicle_id,
                        bbox=(x1, y1, x2, y2),
                        center=center,
                        confidence=conf,
                        class_name=label,
                        direction=direction,
                        velocity=velocity,
                        turn_direction=turn_analysis.turn_direction,
                        angle_change=turn_analysis.angle_change
                    )
                    
                    detections.append(detection)
                    self.detection_count += 1
                    
                except Exception as e:
                    logger.warning(f"Error processing detection: {e}")
                    continue
        
        return detections
    
    def draw_annotations(self, frame: np.ndarray, detections: List[DetectionInfo]) -> np.ndarray:
        """Draw enhanced annotations on frame with grid system visualization"""
        annotated_frame = frame.copy()
        
        # Draw grid system (optional - can be toggled)
        self._draw_grid_overlay(annotated_frame)
        
        # Draw center reference lines for debugging (optional)
        cv2.line(annotated_frame, (self.frame_width//2, 0), (self.frame_width//2, self.frame_height), (100, 100, 100), 1)
        cv2.line(annotated_frame, (0, self.frame_height//2), (self.frame_width, self.frame_height//2), (100, 100, 100), 1)
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Enhanced color mapping for grid-based tracking
            color_map = {
                "Left": (255, 0, 0),     # Blue
                "Right": (0, 0, 255),      # Red
                "Up": (0, 255, 255),      # Yellow
                "Down": (255, 255, 0),    # Cyan
                "Up-Left": (255, 128, 0),   # Blue-ish
                "Up-Right": (0, 128, 255),    # Orange-ish
                "Down-Left": (128, 255, 0), # Yellow-green
                "Down-Right": (0, 255, 128),  # Green-ish
                "Grid-Up": (0, 255, 0),      # Green - Grid movement up
                "Grid-Down": (0, 200, 0),    # Dark Green - Grid movement down
                "Grid-Left": (0, 255, 200),  # Teal - Grid movement left
                "Grid-Right": (200, 255, 0), # Lime - Grid movement right
                "Grid-Jump-Up": (255, 165, 0),    # Orange - Multi-grid jump up
                "Grid-Jump-Down": (255, 140, 0),  # Dark Orange - Multi-grid jump down
                "Grid-Jump-Left": (255, 100, 100), # Light Red - Multi-grid jump left
                "Grid-Jump-Right": (100, 255, 100), # Light Green - Multi-grid jump right
                "Stationary": (128, 128, 128),  # Gray
                "Unknown": (255, 255, 255)      # White
            }
            
            # Get color, default to green for other movements
            color = color_map.get(detection.direction, (0, 255, 0))
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw center point
            cv2.circle(annotated_frame, detection.center, 3, color, -1)
            
            # Simple text showing only turn probability and direction
            # Get turn analysis for probability
            vehicle_id = detection.vehicle_id
            if vehicle_id in self.tracker.vehicle_grid_history:
                turn_analysis = self.tracker.analyze_grid_trajectory(vehicle_id)
                turn_prob = f"{turn_analysis.confidence:.1f}"
            else:
                turn_prob = "0.0"
            
            # Only show turn probability and turn direction
            texts = [f"Turn: {detection.turn_direction.value}", f"Prob: {turn_prob}"]
            
            for i, text in enumerate(texts):
                y_offset = y1 - 10 - (i * 20)
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                
                # Draw black background rectangle
                cv2.rectangle(annotated_frame, 
                            (x1, y_offset - text_size[1] - 2),
                            (x1 + text_size[0] + 4, y_offset + 2),
                            (0, 0, 0), -1)
                
                # Draw white text
                cv2.putText(annotated_frame, text, (x1 + 2, y_offset),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Simplified frame info
        info_text = f"Frame: {self.frame_count}"
        info_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        
        # Draw black background for frame info
        cv2.rectangle(annotated_frame, 
                     (5, 5),
                     (15 + info_size[0], 35 + info_size[1]),
                     (0, 0, 0), -1)
        
        cv2.putText(annotated_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def _draw_grid_overlay(self, frame: np.ndarray):
        """Draw grid overlay on the frame for visualization"""
        # Draw vertical lines
        for i in range(1, self.tracker.grid_cols):
            x = int(i * self.frame_width / self.tracker.grid_cols)
            cv2.line(frame, (x, 0), (x, self.frame_height), (50, 50, 50), 1)
        
        # Draw horizontal lines
        for i in range(1, self.tracker.grid_rows):
            y = int(i * self.frame_height / self.tracker.grid_rows)
            cv2.line(frame, (0, y), (self.frame_width, y), (50, 50, 50), 1)
        
        # Optionally draw grid cell IDs (only for very small grids to avoid clutter)
        if self.tracker.grid_rows <= 8 and self.tracker.grid_cols <= 8:
            cell_width = self.frame_width / self.tracker.grid_cols
            cell_height = self.frame_height / self.tracker.grid_rows
            
            for row in range(self.tracker.grid_rows):
                for col in range(self.tracker.grid_cols):
                    x = int((col + 0.5) * cell_width)
                    y = int((row + 0.5) * cell_height)
                    grid_id = f"{row},{col}"
                    cv2.putText(frame, grid_id, (x-15, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
    
    def save_to_csv(self, detections: List[DetectionInfo], csv_writer):
        """Save enhanced detection data to CSV with turn analysis"""
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Get grid information
            current_cell = self.tracker.get_vehicle_grid_cell(detection.center)
            if current_cell:
                grid_cell_id = current_cell['id']
                grid_row = current_cell['row']
                grid_col = current_cell['col']
            else:
                grid_cell_id = "out_of_bounds"
                grid_row = -1
                grid_col = -1
            
            csv_writer.writerow([
                detection.frame_id,
                detection.vehicle_id,
                detection.class_name,
                x1, y1, x2, y2,
                detection.center[0], detection.center[1],
                detection.direction,
                detection.turn_direction.value,
                f"{detection.angle_change:.2f}",
                f"{detection.confidence:.3f}",
                f"{detection.velocity:.2f}",
                grid_cell_id,
                grid_row,
                grid_col
            ])
    
    def run(self):
        """Main processing loop"""
        # Initialize components
        if not self.initialize_model():
            return False
        
        if not self.initialize_video_capture():
            return False
        
        # Setup CSV file
        try:
            csv_file = open(self.csv_output_path, "w", newline="", encoding='utf-8')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["frame_id", "vehicle_id", "class", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                               "centroid_x", "centroid_y", "direction", "turn_direction", "angle_change", "confidence", "velocity", "grid_cell", "grid_row", "grid_col"])
        except Exception as e:
            logger.error(f"Failed to create CSV file: {e}")
            return False
        
        logger.info(f"Starting video processing with grid-based turn detection ({self.tracker.grid_rows}x{self.tracker.grid_cols} grid)...")
        logger.info(f"Using device: {self.device.upper()}")
        
        # GPU memory optimization
        if self.device == 'cuda':
            torch.cuda.empty_cache()  # Clear GPU cache
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB total")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                
                # Run inference on GPU/CPU
                results = self.model(frame, imgsz=640, conf=self.confidence_threshold, verbose=False, device=self.device)
                
                # Process detections
                detections = self.process_detections(frame, results)
                
                # Create annotated frame
                annotated_frame = self.draw_annotations(frame, detections)
                
                # Save to CSV
                self.save_to_csv(detections, csv_writer)
                
                # Write frame and display
                self.out.write(annotated_frame)
                cv2.imshow("Lane Following Detection - Bird's Eye View", annotated_frame)
                
                # Check for exit
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC key
                    logger.info("Processing interrupted by user")
                    break
                elif key == ord('s'):  # Save screenshot
                    screenshot_path = f"screenshot_frame_{self.frame_count}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    logger.info(f"Screenshot saved: {screenshot_path}")
                
                # Progress logging
                if self.frame_count % 100 == 0:
                    logger.info(f"Processed {self.frame_count} frames, {self.detection_count} detections")
        
        except Exception as e:
            logger.error(f"Error during processing: {e}")
            return False
        
        finally:
            # Cleanup
            self.cleanup(csv_file)
            
        logger.info(f"Processing completed. Total frames: {self.frame_count}, Total detections: {self.detection_count}")
        return True
    
    def cleanup(self, csv_file):
        """Clean up resources including GPU memory"""
        if self.cap:
            self.cap.release()
        if self.out:
            self.out.release()
        if csv_file:
            csv_file.close()
        cv2.destroyAllWindows()
        
        # Clear GPU memory if using CUDA
        if self.device == 'cuda':
            torch.cuda.empty_cache()
            logger.info("GPU memory cleared")

def main():
    """Main function"""
    # Configuration
    MODEL_PATH = "runs/detect/train4/weights/best.pt"
    INPUT_VIDEO = "input_video.mp4"
    OUTPUT_VIDEO = "grid_based_turn_prediction_output.mp4"
    CSV_OUTPUT = "grid_based_turn_predictions.csv"
    
    # Create and run the system with GPU support
    system = TurnPredictionSystem(
        model_path=MODEL_PATH,
        input_video_path=INPUT_VIDEO,
        output_video_path=OUTPUT_VIDEO,
        csv_output_path=CSV_OUTPUT,
        confidence_threshold=0.25,
        device='auto'  # Auto-detect GPU/CPU
    )
    
    success = system.run()
    if success:
        logger.info("Grid-based turn detection system completed successfully")
    else:
        logger.error("Grid-based turn detection system failed")

if __name__ == "__main__":
    main()
