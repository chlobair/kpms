"""
Configuration management for Key Point Motion Sequencing.
Handles loading and validation of configuration files.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Configuration manager for KPMS project."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to configuration file. If None, uses default.
        """
        self.config_path = config_path
        self.config = {}
        self.load_config()
    
    def load_config(self):
        """Load configuration from YAML file."""
        if self.config_path is None:
            # Try to find config file in standard locations
            possible_paths = [
                "config/local_config.yaml",
                "config/sherlock_config.yaml",
                "config.yaml"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    self.config_path = path
                    break
            
            if self.config_path is None:
                raise FileNotFoundError("No configuration file found")
        
        with open(self.config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'kpms.video.fps')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_path(self, key: str, create: bool = True) -> Path:
        """
        Get path from configuration and optionally create it.
        
        Args:
            key: Configuration key for path
            create: Whether to create the path if it doesn't exist
            
        Returns:
            Path object
        """
        path_str = self.get(key)
        if path_str is None:
            raise KeyError(f"Path configuration '{key}' not found")
        
        path = Path(path_str)
        if create and not path.exists():
            path.mkdir(parents=True, exist_ok=True)
        
        return path
    
    def update(self, key: str, value: Any):
        """
        Update configuration value.
        
        Args:
            key: Configuration key using dot notation
            value: New value
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None):
        """
        Save configuration to file.
        
        Args:
            path: Path to save to. If None, uses original path.
        """
        save_path = path or self.config_path
        with open(save_path, 'w') as file:
            yaml.dump(self.config, file, default_flow_style=False, indent=2)
