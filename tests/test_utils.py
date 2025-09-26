# tests/test_utils.py

import pytest
import yaml
from src.utils import load_config

def test_load_config_success(tmp_path):
    """Tests successful loading of a valid config file."""
    config_content = {
        'paths': {'raw_data': 'data/raw'},
        'training': {'test_size': 0.2},
        'prediction': {'model': 'lgbm'}
    }
    config_file = tmp_path / "config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config_content, f)
        
    loaded_config = load_config(config_file)
    
    # Check if required keys are present
    assert 'paths' in loaded_config
    assert 'training' in loaded_config
    assert 'prediction' in loaded_config
    
    # Check if default keys are added
    assert 'monitoring' in loaded_config
    assert 'evaluation' in loaded_config
    
    # Check a specific value
    assert loaded_config['training']['test_size'] == 0.2

def test_load_config_file_not_found():
    """Tests that FileNotFoundError is raised for a missing config file."""
    with pytest.raises(FileNotFoundError):
        load_config("non_existent_config.yaml")

def test_load_config_invalid_yaml(tmp_path):
    """Tests that a ValueError is raised for a malformed YAML file."""
    bad_yaml_content = "paths: [raw_data: 'data/raw'"  # Missing closing bracket
    config_file = tmp_path / "bad_config.yaml"
    config_file.write_text(bad_yaml_content)
    
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_config(config_file)

def test_load_config_missing_required_section(tmp_path):
    """Tests that a ValueError is raised if a required section is missing."""
    config_content = {
        'paths': {'raw_data': 'data/raw'},
        # 'training' section is missing
        'prediction': {'model': 'lgbm'}
    }
    config_file = tmp_path / "missing_section_config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config_content, f)
        
    with pytest.raises(ValueError, match="Missing required configuration section: training"):
        load_config(config_file)