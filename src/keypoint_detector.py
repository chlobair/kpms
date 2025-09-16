"""
Key point detection module for motion sequencing.
Supports multiple detection backends (MediaPipe, OpenPose).
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import mediapipe as mp
from abc import ABC, abstractmethod


class KeypointDetector(ABC):
    """Abstract base class for keypoint detectors."""
    
    @abstractmethod
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect keypoints in an image.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary containing keypoint data
        """
        pass
    
    @abstractmethod
    def draw_keypoints(self, image: np.ndarray, keypoints: Dict[str, Any]) -> np.ndarray:
        """
        Draw keypoints on image.
        
        Args:
            image: Input image
            keypoints: Keypoint data from detect()
            
        Returns:
            Image with keypoints drawn
        """
        pass


class MediaPipeDetector(KeypointDetector):
    """MediaPipe-based keypoint detector."""
    
    def __init__(self, 
                 model_complexity: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize MediaPipe detector.
        
        Args:
            model_complexity: Model complexity (0, 1, or 2)
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect pose keypoints using MediaPipe.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary containing keypoint data
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.pose.process(rgb_image)
        
        keypoints = {
            'landmarks': [],
            'world_landmarks': [],
            'visibility': [],
            'presence': [],
            'detected': False
        }
        
        if results.pose_landmarks:
            keypoints['detected'] = True
            
            # Extract 2D landmarks
            for landmark in results.pose_landmarks.landmark:
                keypoints['landmarks'].append([landmark.x, landmark.y])
                keypoints['visibility'].append(landmark.visibility)
                keypoints['presence'].append(landmark.presence)
            
            # Extract 3D world landmarks if available
            if results.pose_world_landmarks:
                for landmark in results.pose_world_landmarks.landmark:
                    keypoints['world_landmarks'].append([landmark.x, landmark.y, landmark.z])
        
        return keypoints
    
    def draw_keypoints(self, image: np.ndarray, keypoints: Dict[str, Any]) -> np.ndarray:
        """
        Draw MediaPipe keypoints on image.
        
        Args:
            image: Input image
            keypoints: Keypoint data from detect()
            
        Returns:
            Image with keypoints drawn
        """
        if not keypoints['detected']:
            return image
        
        # Create a copy of the image
        annotated_image = image.copy()
        
        # Convert to RGB for MediaPipe drawing
        rgb_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        # Create pose landmarks object
        pose_landmarks = self.mp_pose.PoseLandmark
        landmarks = []
        
        for i, (x, y) in enumerate(keypoints['landmarks']):
            landmark = self.mp_pose.PoseLandmark(i)
            landmark.x = x
            landmark.y = y
            landmark.z = 0.0
            landmark.visibility = keypoints['visibility'][i]
            landmark.presence = keypoints['presence'][i]
            landmarks.append(landmark)
        
        # Draw the pose annotation on the image
        self.mp_drawing.draw_landmarks(
            rgb_image,
            type(pose_landmarks)(landmarks),
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )
        
        # Convert back to BGR
        annotated_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        
        return annotated_image


class KeypointProcessor:
    """Process and analyze keypoint sequences."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize keypoint processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.smoothing_window = config.get('motion', {}).get('smoothing_window', 5)
        self.velocity_threshold = config.get('motion', {}).get('velocity_threshold', 0.1)
        self.acceleration_threshold = config.get('motion', {}).get('acceleration_threshold', 0.05)
    
    def smooth_keypoints(self, keypoints_sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply smoothing to keypoint sequence.
        
        Args:
            keypoints_sequence: List of keypoint dictionaries
            
        Returns:
            Smoothed keypoint sequence
        """
        if len(keypoints_sequence) < self.smoothing_window:
            return keypoints_sequence
        
        smoothed_sequence = []
        
        for i in range(len(keypoints_sequence)):
            if not keypoints_sequence[i]['detected']:
                smoothed_sequence.append(keypoints_sequence[i])
                continue
            
            # Get window for smoothing
            start_idx = max(0, i - self.smoothing_window // 2)
            end_idx = min(len(keypoints_sequence), i + self.smoothing_window // 2 + 1)
            
            window_keypoints = keypoints_sequence[start_idx:end_idx]
            valid_keypoints = [kp for kp in window_keypoints if kp['detected']]
            
            if not valid_keypoints:
                smoothed_sequence.append(keypoints_sequence[i])
                continue
            
            # Smooth landmarks
            smoothed_landmarks = []
            num_landmarks = len(valid_keypoints[0]['landmarks'])
            
            for j in range(num_landmarks):
                x_coords = [kp['landmarks'][j][0] for kp in valid_keypoints]
                y_coords = [kp['landmarks'][j][1] for kp in valid_keypoints]
                
                smoothed_x = np.mean(x_coords)
                smoothed_y = np.mean(y_coords)
                smoothed_landmarks.append([smoothed_x, smoothed_y])
            
            # Create smoothed keypoint data
            smoothed_kp = keypoints_sequence[i].copy()
            smoothed_kp['landmarks'] = smoothed_landmarks
            smoothed_sequence.append(smoothed_kp)
        
        return smoothed_sequence
    
    def calculate_velocity(self, keypoints_sequence: List[Dict[str, Any]]) -> List[np.ndarray]:
        """
        Calculate velocity for each keypoint over time.
        
        Args:
            keypoints_sequence: List of keypoint dictionaries
            
        Returns:
            List of velocity arrays for each frame
        """
        velocities = []
        
        for i in range(len(keypoints_sequence)):
            if i == 0 or not keypoints_sequence[i]['detected'] or not keypoints_sequence[i-1]['detected']:
                velocities.append(np.zeros(len(keypoints_sequence[i]['landmarks'])))
                continue
            
            current_landmarks = np.array(keypoints_sequence[i]['landmarks'])
            previous_landmarks = np.array(keypoints_sequence[i-1]['landmarks'])
            
            velocity = np.linalg.norm(current_landmarks - previous_landmarks, axis=1)
            velocities.append(velocity)
        
        return velocities
    
    def calculate_acceleration(self, velocities: List[np.ndarray]) -> List[np.ndarray]:
        """
        Calculate acceleration from velocity sequence.
        
        Args:
            velocities: List of velocity arrays
            
        Returns:
            List of acceleration arrays for each frame
        """
        accelerations = []
        
        for i in range(len(velocities)):
            if i == 0:
                accelerations.append(np.zeros_like(velocities[i]))
                continue
            
            acceleration = velocities[i] - velocities[i-1]
            accelerations.append(acceleration)
        
        return accelerations
