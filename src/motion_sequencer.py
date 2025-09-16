"""
Motion sequencing module for analyzing and segmenting keypoint motion patterns.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import deque
import logging


class MotionSequencer:
    """Analyze and sequence keypoint motion patterns."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize motion sequencer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.window_size = config.get('sequence', {}).get('window_size', 30)
        self.overlap = config.get('sequence', {}).get('overlap', 0.5)
        self.min_sequence_length = config.get('sequence', {}).get('min_sequence_length', 10)
        
        self.logger = logging.getLogger(__name__)
    
    def extract_motion_features(self, keypoints_sequence: List[Dict[str, Any]]) -> np.ndarray:
        """
        Extract motion features from keypoint sequence.
        
        Args:
            keypoints_sequence: List of keypoint dictionaries
            
        Returns:
            Feature matrix of shape (n_frames, n_features)
        """
        features = []
        
        for i, keypoints in enumerate(keypoints_sequence):
            if not keypoints['detected']:
                # Use zero features for undetected frames
                features.append(np.zeros(33 * 3))  # 33 keypoints * 3 features each
                continue
            
            landmarks = np.array(keypoints['landmarks'])
            
            # Extract position features
            position_features = landmarks.flatten()
            
            # Extract velocity features (if not first frame)
            if i > 0 and keypoints_sequence[i-1]['detected']:
                prev_landmarks = np.array(keypoints_sequence[i-1]['landmarks'])
                velocity = landmarks - prev_landmarks
                velocity_features = velocity.flatten()
            else:
                velocity_features = np.zeros_like(position_features)
            
            # Extract acceleration features (if not first two frames)
            if i > 1 and keypoints_sequence[i-1]['detected'] and keypoints_sequence[i-2]['detected']:
                prev_landmarks = np.array(keypoints_sequence[i-1]['landmarks'])
                prev_prev_landmarks = np.array(keypoints_sequence[i-2]['landmarks'])
                acceleration = landmarks - 2 * prev_landmarks + prev_prev_landmarks
                acceleration_features = acceleration.flatten()
            else:
                acceleration_features = np.zeros_like(position_features)
            
            # Combine all features
            frame_features = np.concatenate([
                position_features,
                velocity_features,
                acceleration_features
            ])
            
            features.append(frame_features)
        
        return np.array(features)
    
    def create_sequences(self, features: np.ndarray) -> List[np.ndarray]:
        """
        Create overlapping sequences from feature matrix.
        
        Args:
            features: Feature matrix of shape (n_frames, n_features)
            
        Returns:
            List of sequence arrays
        """
        sequences = []
        step_size = int(self.window_size * (1 - self.overlap))
        
        for start_idx in range(0, len(features) - self.window_size + 1, step_size):
            end_idx = start_idx + self.window_size
            sequence = features[start_idx:end_idx]
            
            # Check if sequence has enough valid frames
            valid_frames = np.any(sequence != 0, axis=1).sum()
            if valid_frames >= self.min_sequence_length:
                sequences.append(sequence)
        
        return sequences
    
    def detect_motion_segments(self, keypoints_sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Detect motion segments based on keypoint movement.
        
        Args:
            keypoints_sequence: List of keypoint dictionaries
            
        Returns:
            List of motion segment dictionaries
        """
        segments = []
        current_segment = None
        
        for i, keypoints in enumerate(keypoints_sequence):
            if not keypoints['detected']:
                if current_segment is not None:
                    # End current segment
                    current_segment['end_frame'] = i - 1
                    current_segment['length'] = current_segment['end_frame'] - current_segment['start_frame'] + 1
                    segments.append(current_segment)
                    current_segment = None
                continue
            
            # Calculate motion intensity
            motion_intensity = self._calculate_motion_intensity(keypoints, i, keypoints_sequence)
            
            if motion_intensity > 0.1:  # Threshold for significant motion
                if current_segment is None:
                    # Start new segment
                    current_segment = {
                        'start_frame': i,
                        'motion_intensities': [motion_intensity],
                        'keypoints': [keypoints]
                    }
                else:
                    # Continue current segment
                    current_segment['motion_intensities'].append(motion_intensity)
                    current_segment['keypoints'].append(keypoints)
            else:
                if current_segment is not None:
                    # End current segment
                    current_segment['end_frame'] = i - 1
                    current_segment['length'] = current_segment['end_frame'] - current_segment['start_frame'] + 1
                    current_segment['avg_motion_intensity'] = np.mean(current_segment['motion_intensities'])
                    segments.append(current_segment)
                    current_segment = None
        
        # Handle case where segment continues to end
        if current_segment is not None:
            current_segment['end_frame'] = len(keypoints_sequence) - 1
            current_segment['length'] = current_segment['end_frame'] - current_segment['start_frame'] + 1
            current_segment['avg_motion_intensity'] = np.mean(current_segment['motion_intensities'])
            segments.append(current_segment)
        
        return segments
    
    def _calculate_motion_intensity(self, keypoints: Dict[str, Any], frame_idx: int, 
                                  keypoints_sequence: List[Dict[str, Any]]) -> float:
        """
        Calculate motion intensity for a frame.
        
        Args:
            keypoints: Current frame keypoints
            frame_idx: Current frame index
            keypoints_sequence: Full keypoint sequence
            
        Returns:
            Motion intensity value
        """
        if frame_idx == 0:
            return 0.0
        
        prev_keypoints = keypoints_sequence[frame_idx - 1]
        if not prev_keypoints['detected']:
            return 0.0
        
        current_landmarks = np.array(keypoints['landmarks'])
        prev_landmarks = np.array(prev_keypoints['landmarks'])
        
        # Calculate displacement for each keypoint
        displacement = np.linalg.norm(current_landmarks - prev_landmarks, axis=1)
        
        # Return mean displacement as motion intensity
        return np.mean(displacement)
    
    def classify_motion_type(self, sequence: np.ndarray) -> str:
        """
        Classify the type of motion in a sequence.
        
        Args:
            sequence: Feature sequence of shape (window_size, n_features)
            
        Returns:
            Motion type classification
        """
        # Simple classification based on feature statistics
        # This can be enhanced with more sophisticated ML models
        
        # Calculate motion statistics
        position_features = sequence[:, :33*2]  # First 66 features are positions
        velocity_features = sequence[:, 33*2:33*4]  # Next 66 features are velocities
        acceleration_features = sequence[:, 33*4:]  # Last 66 features are accelerations
        
        # Calculate motion characteristics
        avg_velocity = np.mean(np.linalg.norm(velocity_features, axis=1))
        avg_acceleration = np.mean(np.linalg.norm(acceleration_features, axis=1))
        velocity_variance = np.var(np.linalg.norm(velocity_features, axis=1))
        
        # Simple classification rules
        if avg_velocity < 0.01:
            return "static"
        elif avg_velocity < 0.05 and velocity_variance < 0.001:
            return "slow_steady"
        elif avg_velocity < 0.1 and velocity_variance > 0.01:
            return "moderate_variable"
        elif avg_acceleration > 0.1:
            return "rapid_changing"
        else:
            return "fast_steady"
    
    def analyze_sequence_patterns(self, sequences: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyze patterns across multiple sequences.
        
        Args:
            sequences: List of sequence arrays
            
        Returns:
            Dictionary containing pattern analysis results
        """
        if not sequences:
            return {"error": "No sequences provided"}
        
        # Calculate sequence statistics
        sequence_lengths = [len(seq) for seq in sequences]
        sequence_features = np.array([np.mean(seq, axis=0) for seq in sequences])
        
        # Calculate pattern statistics
        pattern_stats = {
            "num_sequences": len(sequences),
            "avg_sequence_length": np.mean(sequence_lengths),
            "std_sequence_length": np.std(sequence_lengths),
            "min_sequence_length": np.min(sequence_lengths),
            "max_sequence_length": np.max(sequence_lengths),
            "feature_means": np.mean(sequence_features, axis=0),
            "feature_stds": np.std(sequence_features, axis=0)
        }
        
        # Classify motion types
        motion_types = [self.classify_motion_type(seq) for seq in sequences]
        pattern_stats["motion_type_distribution"] = {
            motion_type: motion_types.count(motion_type) 
            for motion_type in set(motion_types)
        }
        
        return pattern_stats
