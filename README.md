# Key Point Motion Sequencing (KPMS)

A comprehensive framework for analyzing human motion through keypoint detection and motion sequencing, designed for use with Stanford's Sherlock computing cluster and Oak storage system.

## Features

- **Multi-backend Keypoint Detection**: Support for MediaPipe and OpenPose
- **Motion Analysis**: Velocity, acceleration, and motion intensity calculations
- **Sequence Segmentation**: Automatic detection and segmentation of motion patterns
- **Batch Processing**: Process multiple videos efficiently
- **Cluster Computing**: Optimized for Stanford Sherlock cluster
- **Data Management**: Integration with Oak storage system
- **Visualization**: Create annotated videos with keypoint overlays

## Installation

### Local Development

1. Clone the repository:
```bash
git clone <your-github-repo-url>
cd kpms
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Stanford Sherlock Cluster Setup

1. Connect to Sherlock:
```bash
ssh your_username@login.sherlock.stanford.edu
```

2. Load required modules:
```bash
module load python/3.9.0
module load cuda/11.8  # If using GPU
```

3. Create conda environment:
```bash
conda create -n kpms_env python=3.9
conda activate kpms_env
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

### Local Configuration

Edit `config/local_config.yaml` to set up your local environment:

```yaml
local:
  data_root: "/path/to/your/data"
  output_root: "/path/to/your/outputs"
  model_root: "/path/to/your/models"

oak:
  server: "your_oak_server.stanford.edu"
  username: "your_username"
  data_path: "/path/to/your/data"
  mount_point: "/Volumes/oak"
```

### Sherlock Configuration

Edit `config/sherlock_config.yaml` for cluster settings:

```yaml
cluster:
  name: "sherlock"
  partition: "normal"  # or "gpu"
  time_limit: "24:00:00"
  memory: "32G"
  cpus: 8

slurm:
  account: "your_account_name"
  email: "your_email@stanford.edu"
```

## Usage

### Local Processing

Process a single video:
```bash
python -m src.main --video path/to/video.mp4 --output outputs/ --save_keypoints --save_sequences
```

Process multiple videos:
```bash
python -m src.main --video_dir path/to/videos/ --output outputs/ --save_keypoints --save_sequences
```

Create visualization:
```bash
python -m src.main --video path/to/video.mp4 --create_visualization --output outputs/
```

### Sherlock Cluster Processing

1. Prepare your job script by editing `scripts/sherlock_job_template.sh`:
   - Update account name and email
   - Set your Oak storage path
   - Adjust resource requirements

2. Submit job:
```bash
sbatch scripts/sherlock_job_template.sh
```

3. Monitor job:
```bash
squeue -u your_username
```

## Project Structure

```
kpms/
├── config/                 # Configuration files
│   ├── local_config.yaml
│   └── sherlock_config.yaml
├── data/                   # Data directory (ignored by git)
│   ├── raw/               # Raw video files
│   ├── processed/         # Processed data
│   └── external/          # External datasets
├── models/                # Model files (ignored by git)
├── outputs/               # Output results (ignored by git)
├── scripts/               # Utility scripts
│   └── sherlock_job_template.sh
├── src/                   # Source code
│   ├── __init__.py
│   ├── config.py          # Configuration management
│   ├── keypoint_detector.py  # Keypoint detection
│   ├── motion_sequencer.py   # Motion analysis
│   ├── video_processor.py    # Video processing
│   └── main.py            # Main entry point
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## Data Management

### Oak Storage Integration

The framework is designed to work with Stanford's Oak storage system:

1. **Data Storage**: Store large video datasets on Oak
2. **Results Storage**: Save processing results back to Oak
3. **Mount Points**: Use local mount points for easy access

### Data Organization

```
oak/your_group/your_username/
├── data/
│   ├── raw_videos/       # Original video files
│   ├── processed/        # Processed keypoint data
│   └── sequences/        # Motion sequences
├── results/
│   ├── analysis/         # Analysis results
│   └── visualizations/   # Visualization videos
└── models/               # Trained models
```

## Key Components

### KeypointDetector

Detects human pose keypoints using MediaPipe or OpenPose:
- 33 body keypoints (MediaPipe)
- Confidence scoring
- 3D world coordinates (MediaPipe)

### MotionSequencer

Analyzes motion patterns and creates sequences:
- Motion intensity calculation
- Velocity and acceleration analysis
- Automatic motion segmentation
- Sequence classification

### VideoProcessor

Handles video processing pipeline:
- Video loading and preprocessing
- Batch processing capabilities
- Result saving (HDF5, JSON)
- Visualization generation

## Output Formats

### HDF5 Format

Results are saved in HDF5 format for efficient storage:
- Keypoint coordinates and confidence scores
- Motion sequences and features
- Processing statistics
- Video metadata

### JSON Format

Human-readable format for analysis:
- Processing statistics
- Motion segment information
- Pattern analysis results

## Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**: Ensure CUDA is properly installed and configured
2. **Memory Issues**: Reduce batch size or use smaller video resolutions
3. **File Permissions**: Check Oak storage permissions
4. **Module Loading**: Verify Sherlock module versions

### Performance Optimization

1. **Batch Processing**: Process multiple videos in parallel
2. **Resolution**: Use appropriate video resolution for your needs
3. **Sequence Length**: Adjust window size based on motion complexity
4. **Storage**: Use SSD storage for temporary files

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions or issues:
- Create an issue on GitHub
- Contact the development team
- Check the documentation

## Acknowledgments

- Stanford Research Computing Center for Sherlock cluster access
- MediaPipe team for pose estimation models
- OpenPose team for alternative pose estimation
