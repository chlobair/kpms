"""
Video processing module for key point motion sequencing.
Handles video loading, processing, and keypoint extraction.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Generator
import logging
from pathlib import Path
import h5py
import json
from tqdm import tqdm

from .keypoint_detector import KeypointDetector, MediaPipeDetector
from .motion_sequencer import MotionSequencer


class VideoProcessor:
    """Process videos for keypoint motion sequencing."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize video processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize keypoint detector
        detector_type = config.get('kpms', {}).get('keypoints', {}).get('model', 'mediapipe')
        if detector_type == 'mediapipe':
            self.detector = MediaPipeDetector(
                min_detection_confidence=config.get('kpms', {}).get('keypoints', {}).get('confidence_threshold', 0.5)
            )
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")
        
        # Initialize motion sequencer
        self.sequencer = MotionSequencer(config.get('kpms', {}))
        
        # Video processing parameters
        self.target_fps = config.get('kpms', {}).get('video', {}).get('fps', 30)
        self.target_resolution = config.get('kpms', {}).get('video', {}).get('resolution', [1920, 1080])
    
    def load_video(self, video_path: str) -> cv2.VideoCapture:
        """
        Load video from file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            OpenCV VideoCapture object
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        self.logger.info(f"Loaded video: {video_path}")
        self.logger.info(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
        self.logger.info(f"Frame count: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
        self.logger.info(f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        
        return cap
    
    def process_video(self, video_path: str, output_path: Optional[str] = None, 
                     save_keypoints: bool = True, save_sequences: bool = True) -> Dict[str, Any]:
        """
        Process entire video for keypoint motion sequencing.
        
        Args:
            video_path: Path to input video
            output_path: Path to save results (optional)
            save_keypoints: Whether to save keypoint data
            save_sequences: Whether to save motion sequences
            
        Returns:
            Dictionary containing processing results
        """
        cap = self.load_video(video_path)
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize results
        results = {
            'video_info': {
                'path': str(video_path),
                'fps': fps,
                'frame_count': frame_count,
                'resolution': [width, height]
            },
            'keypoints': [],
            'motion_segments': [],
            'sequences': [],
            'processing_stats': {}
        }
        
        # Process frames
        keypoints_sequence = []
        frame_idx = 0
        
        self.logger.info(f"Processing {frame_count} frames...")
        
        with tqdm(total=frame_count, desc="Processing frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect keypoints
                keypoints = self.detector.detect(frame)
                keypoints['frame_idx'] = frame_idx
                keypoints['timestamp'] = frame_idx / fps
                
                keypoints_sequence.append(keypoints)
                results['keypoints'].append(keypoints)
                
                frame_idx += 1
                pbar.update(1)
        
        cap.release()
        
        # Process motion sequences
        self.logger.info("Analyzing motion sequences...")
        
        # Smooth keypoints
        smoothed_keypoints = self.sequencer.smooth_keypoints(keypoints_sequence)
        
        # Detect motion segments
        motion_segments = self.sequencer.detect_motion_segments(smoothed_keypoints)
        results['motion_segments'] = motion_segments
        
        # Extract features and create sequences
        features = self.sequencer.extract_motion_features(smoothed_keypoints)
        sequences = self.sequencer.create_sequences(features)
        results['sequences'] = sequences
        
        # Analyze patterns
        pattern_analysis = self.sequencer.analyze_sequence_patterns(sequences)
        results['pattern_analysis'] = pattern_analysis
        
        # Calculate processing statistics
        detected_frames = sum(1 for kp in keypoints_sequence if kp['detected'])
        results['processing_stats'] = {
            'total_frames': frame_count,
            'detected_frames': detected_frames,
            'detection_rate': detected_frames / frame_count,
            'num_motion_segments': len(motion_segments),
            'num_sequences': len(sequences)
        }
        
        # Save results if output path provided
        if output_path:
            self.save_results(results, output_path, save_keypoints, save_sequences)
        
        self.logger.info(f"Processing complete. Detected {detected_frames}/{frame_count} frames")
        self.logger.info(f"Found {len(motion_segments)} motion segments and {len(sequences)} sequences")
        
        return results
    
    def process_video_batch(self, video_paths: List[str], output_dir: str) -> List[Dict[str, Any]]:
        """
        Process multiple videos in batch.
        
        Args:
            video_paths: List of video file paths
            output_dir: Directory to save results
            
        Returns:
            List of processing results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = []
        
        for video_path in video_paths:
            self.logger.info(f"Processing video: {video_path}")
            
            # Create output filename
            video_name = Path(video_path).stem
            output_path = output_dir / f"{video_name}_results.h5"
            
            try:
                result = self.process_video(video_path, str(output_path))
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {video_path}: {e}")
                results.append({'error': str(e), 'video_path': video_path})
        
        return results
    
    def save_results(self, results: Dict[str, Any], output_path: str, 
                    save_keypoints: bool = True, save_sequences: bool = True):
        """
        Save processing results to file.
        
        Args:
            results: Processing results dictionary
            output_path: Path to save results
            save_keypoints: Whether to save keypoint data
            save_sequences: Whether to save motion sequences
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix == '.h5':
            # Save as HDF5
            with h5py.File(output_path, 'w') as f:
                # Save video info
                f.attrs['video_path'] = results['video_info']['path']
                f.attrs['fps'] = results['video_info']['fps']
                f.attrs['frame_count'] = results['video_info']['frame_count']
                f.attrs['resolution'] = results['video_info']['resolution']
                
                # Save processing stats
                for key, value in results['processing_stats'].items():
                    f.attrs[key] = value
                
                # Save keypoints if requested
                if save_keypoints and results['keypoints']:
                    keypoints_group = f.create_group('keypoints')
                    
                    # Extract keypoint data
                    landmarks = []
                    visibility = []
                    presence = []
                    detected = []
                    frame_indices = []
                    timestamps = []
                    
                    for kp in results['keypoints']:
                        landmarks.append(kp['landmarks'])
                        visibility.append(kp['visibility'])
                        presence.append(kp['presence'])
                        detected.append(kp['detected'])
                        frame_indices.append(kp['frame_idx'])
                        timestamps.append(kp['timestamp'])
                    
                    keypoints_group.create_dataset('landmarks', data=np.array(landmarks))
                    keypoints_group.create_dataset('visibility', data=np.array(visibility))
                    keypoints_group.create_dataset('presence', data=np.array(presence))
                    keypoints_group.create_dataset('detected', data=np.array(detected))
                    keypoints_group.create_dataset('frame_indices', data=np.array(frame_indices))
                    keypoints_group.create_dataset('timestamps', data=np.array(timestamps))
                
                # Save sequences if requested
                if save_sequences and results['sequences']:
                    sequences_group = f.create_group('sequences')
                    for i, seq in enumerate(results['sequences']):
                        sequences_group.create_dataset(f'sequence_{i}', data=seq)
                
                # Save motion segments
                if results['motion_segments']:
                    segments_group = f.create_group('motion_segments')
                    for i, segment in enumerate(results['motion_segments']):
                        segment_group = segments_group.create_group(f'segment_{i}')
                        segment_group.attrs['start_frame'] = segment['start_frame']
                        segment_group.attrs['end_frame'] = segment['end_frame']
                        segment_group.attrs['length'] = segment['length']
                        segment_group.attrs['avg_motion_intensity'] = segment['avg_motion_intensity']
        
        elif output_path.suffix == '.json':
            # Save as JSON (without numpy arrays)
            json_results = results.copy()
            
            # Convert numpy arrays to lists
            if 'sequences' in json_results:
                json_results['sequences'] = [seq.tolist() for seq in json_results['sequences']]
            
            if 'keypoints' in json_results:
                for kp in json_results['keypoints']:
                    if 'landmarks' in kp:
                        kp['landmarks'] = kp['landmarks'].tolist() if isinstance(kp['landmarks'], np.ndarray) else kp['landmarks']
                    if 'visibility' in kp:
                        kp['visibility'] = kp['visibility'].tolist() if isinstance(kp['visibility'], np.ndarray) else kp['visibility']
                    if 'presence' in kp:
                        kp['presence'] = kp['presence'].tolist() if isinstance(kp['presence'], np.ndarray) else kp['presence']
            
            with open(output_path, 'w') as f:
                json.dump(json_results, f, indent=2)
        
        self.logger.info(f"Results saved to: {output_path}")
    
    def create_visualization(self, video_path: str, keypoints_sequence: List[Dict[str, Any]], 
                           output_path: str, fps: float = 30.0):
        """
        Create visualization video with keypoints overlaid.
        
        Args:
            video_path: Path to original video
            keypoints_sequence: List of keypoint data
            output_path: Path to save visualization video
            fps: Output video FPS
        """
        cap = self.load_video(video_path)
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        
        self.logger.info("Creating visualization video...")
        
        with tqdm(total=len(keypoints_sequence), desc="Creating visualization") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx < len(keypoints_sequence):
                    keypoints = keypoints_sequence[frame_idx]
                    if keypoints['detected']:
                        frame = self.detector.draw_keypoints(frame, keypoints)
                
                out.write(frame)
                frame_idx += 1
                pbar.update(1)
        
        cap.release()
        out.release()
        
        self.logger.info(f"Visualization saved to: {output_path}")
