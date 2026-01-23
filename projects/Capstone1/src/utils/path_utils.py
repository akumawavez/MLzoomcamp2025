"""Utility functions for path resolution in notebooks."""

import sys
from pathlib import Path
import os


def setup_project_path():
    """
    Setup project root path and add to sys.path.
    This function should be called at the start of notebooks.
    
    Returns:
        Path object pointing to project root
    """
    # Get current working directory
    current_dir = Path(os.getcwd())
    
    # If we're in notebooks directory, go up one level
    if current_dir.name == 'notebooks':
        project_root = current_dir.parent
    # Otherwise, search for the project root (directory containing 'src' and 'notebooks')
    else:
        project_root = current_dir
        for parent in current_dir.parents:
            if (parent / 'src').exists() and (parent / 'notebooks').exists():
                project_root = parent
                break
    
    # Add to sys.path if not already there
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    
    # Change to project root directory
    os.chdir(project_root)
    
    return project_root

