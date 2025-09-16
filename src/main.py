"""
Main entry point for Key Point Motion Sequencing (KPMS).
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .config import Config
from .video_processor import VideoProcessor


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('kpms.log')
        ]
    )


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Key Point Motion Sequencing")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--video_dir", type=str, help="Directory containing video files")
    parser.add_argument("--output", type=str, help="Output directory for results")
    parser.add_argument("--data_path", type=str, help="Path to data directory")
    parser.add_argument("--output_path", type=str, help="Path to output directory")
    parser.add_argument("--log_level", type=str, default="INFO", help="Logging level")
    parser.add_argument("--save_keypoints", action="store_true", help="Save keypoint data")
    parser.add_argument("--save_sequences", action="store_true", help="Save motion sequences")
    parser.add_argument("--create_visualization", action="store_true", help="Create visualization video")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        config = Config(args.config)
        logger.info(f"Loaded configuration from: {config.config_path}")
        
        # Initialize video processor
        processor = VideoProcessor(config.config)
        logger.info("Initialized video processor")
        
        # Process single video
        if args.video:
            logger.info(f"Processing single video: {args.video}")
            
            output_path = args.output or "outputs/results.h5"
            results = processor.process_video(
                args.video, 
                output_path,
                save_keypoints=args.save_keypoints,
                save_sequences=args.save_sequences
            )
            
            # Create visualization if requested
            if args.create_visualization:
                vis_output = Path(output_path).parent / f"{Path(args.video).stem}_visualization.mp4"
                processor.create_visualization(
                    args.video,
                    results['keypoints'],
                    str(vis_output),
                    results['video_info']['fps']
                )
            
            logger.info("Single video processing complete")
        
        # Process multiple videos
        elif args.video_dir:
            logger.info(f"Processing videos from directory: {args.video_dir}")
            
            video_dir = Path(args.video_dir)
            if not video_dir.exists():
                raise FileNotFoundError(f"Video directory not found: {video_dir}")
            
            # Find video files
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
            video_files = []
            for ext in video_extensions:
                video_files.extend(video_dir.glob(f"*{ext}"))
                video_files.extend(video_dir.glob(f"*{ext.upper()}"))
            
            if not video_files:
                logger.warning(f"No video files found in {video_dir}")
                return
            
            logger.info(f"Found {len(video_files)} video files")
            
            output_dir = args.output or "outputs"
            results = processor.process_video_batch(
                [str(f) for f in video_files],
                output_dir
            )
            
            logger.info("Batch video processing complete")
        
        else:
            logger.error("Please provide either --video or --video_dir")
            parser.print_help()
            return 1
        
        logger.info("Processing completed successfully")
        return 0
        
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
