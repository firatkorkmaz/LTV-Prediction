# src/utils.py

import os
import re
import sys
import yaml
import psutil
import GPUtil
import logging
import platform
import requests
import subprocess
import numpy as np
from tqdm import tqdm
import logging.handlers
from scipy import stats
from pathlib import Path
from typing import Any, Dict
from datetime import datetime

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Loads a YAML configuration file with error handling."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Validate required sections
        required_sections = ['paths', 'training', 'prediction']
        for section in required_sections:
            if section not in config:
                raise ValueError(f"Missing required configuration section: {section}")
        
        # Set default values for optional configurations
        config.setdefault('ab_testing', {})
        config.setdefault('monitoring', {})
        config.setdefault('evaluation', {})
        config.setdefault('logging', {})
        config.setdefault('performance', {})
        config.setdefault('data_quality', {})
        
        return config
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML configuration file: {e}")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Error loading configuration: {e}")

def setup_logging(log_path_str: str, run_mode: str, config: Dict[str, Any] = None):
    """
    Sets up comprehensive logging with rotation, multiple handlers, and mode-specific files.
    
    Args:
        log_path_str: Base path for log files
        run_mode: Current run mode (train, predict, etc.)
        config: Configuration dictionary with logging settings
    """
    # Get logging configuration with defaults
    if config is None:
        config = {}
    
    logging_config = config.get('logging', {})
    log_level = getattr(logging, logging_config.get('level', 'INFO').upper())
    log_format = logging_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    base_path = Path(log_path_str)
    log_dir = base_path.parent
    log_stem = base_path.stem  # This will be 'pipeline'
    
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Remove existing handlers to avoid duplicate logs
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Use a timestamp for unique, sortable filenames
    timestamp = datetime.now().strftime("%Y.%m.%d_%H-%M-%S")
    
    # Main log file for this run
    main_log_filename = f"{log_stem}_{run_mode}_{timestamp}.log"
    main_log_path = log_dir / main_log_filename
    
    # Create formatters
    detailed_formatter = logging.Formatter(log_format)
    console_formatter = logging.Formatter(log_format)
    
    # File handler with rotation
    rotation_config = logging_config.get('rotation', {})
    if rotation_config.get('enabled', True):
        max_bytes = rotation_config.get('max_bytes', 10485760)  # 10MB default
        backup_count = rotation_config.get('backup_count', 5)
        
        file_handler = logging.handlers.RotatingFileHandler(
            main_log_path, 
            maxBytes=max_bytes, 
            backupCount=backup_count,
            encoding='utf-8'
        )
    else:
        file_handler = logging.FileHandler(main_log_path, mode='w', encoding='utf-8')
    
    file_handler.setLevel(log_level)
    file_handler.setFormatter(detailed_formatter)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    
    # Configure root logger
    root_logger.setLevel(log_level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    # Setup separate loggers for different components if configured
    separate_loggers = logging_config.get('separate_loggers', {})
    for logger_name, logger_path in separate_loggers.items():
        if logger_name.lower() in run_mode.lower():
            component_logger = logging.getLogger(logger_name)
            component_path = Path(logger_path)
            component_path.parent.mkdir(parents=True, exist_ok=True)
            
            if rotation_config.get('enabled', True):
                component_handler = logging.handlers.RotatingFileHandler(
                    component_path,
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding='utf-8'
                )
            else:
                component_handler = logging.FileHandler(component_path, mode='a', encoding='utf-8')
                
            component_handler.setLevel(log_level)
            component_handler.setFormatter(detailed_formatter)
            component_logger.addHandler(component_handler)
            component_logger.setLevel(log_level)
    
    # Log system information for debugging
    logging.info(f"Logging setup complete. Main log file: {main_log_path}")
    logging.info(f"Log level: {logging.getLevelName(log_level)}")
    logging.info(f"Python version: {sys.version}")
    logging.info(f"Current working directory: {os.getcwd()}")
    
    # Set third-party library log levels to reduce noise
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    
    return main_log_path

def validate_data_quality(df, config: Dict[str, Any]) -> bool:
    """
    Validates data quality based on configuration rules.
    
    Args:
        df: DataFrame to validate
        config: Configuration dictionary with data quality rules
    
    Returns:
        bool: True if data passes all quality checks
    """
    quality_config = config.get('data_quality', {})
    
    if not quality_config:
        logging.info("No data quality configuration found. Skipping validation.")
        return True
    
    logging.info("--- Starting Data Quality Validation ---")
    
    # Check missing value thresholds
    max_missing_pct = quality_config.get('max_missing_percentage', 0.1)
    missing_violations = []
    
    for column in df.columns:
        missing_pct = df[column].isnull().mean()
        if missing_pct > max_missing_pct:
            missing_violations.append(f"{column}: {missing_pct:.1%} missing")
    
    if missing_violations:
        logging.warning(f"Columns exceeding missing value threshold ({max_missing_pct:.1%}):")
        for violation in missing_violations:
            logging.warning(f"  - {violation}")
    
    # Outlier detection
    outlier_config = quality_config.get('outlier_detection', {})
    if outlier_config.get('enabled', True):
        method = outlier_config.get('method', 'iqr')
        threshold = outlier_config.get('threshold', 3.0)
        
        numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns
        outlier_counts = {}
        
        for column in numeric_columns:
            if method == 'iqr':
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(df[column].dropna()))
                outliers = df[z_scores > threshold]
            else:
                continue  # Skip unknown methods
            
            if len(outliers) > 0:
                outlier_counts[column] = len(outliers)
        
        if outlier_counts:
            logging.info("Outliers detected:")
            for column, count in outlier_counts.items():
                logging.info(f"  - {column}: {count} outliers ({count/len(df):.1%})")
    
    # Validation rules
    validation_rules = quality_config.get('validation_rules', {})
    validation_passed = True
    
    if validation_rules.get('revenue_positive', False):
        revenue_columns = [col for col in df.columns if 'revenue' in col.lower()]
        for column in revenue_columns:
            if column in df.columns:
                negative_count = (df[column] < 0).sum()
                if negative_count > 0:
                    logging.warning(f"Found {negative_count} negative values in {column}")
                    validation_passed = False
    
    if validation_rules.get('date_range_check', False):
        date_columns = [col for col in df.columns if 'date' in col.lower()]
        for column in date_columns:
            if column in df.columns and df[column].dtype == 'datetime64[ns]':
                min_date = df[column].min()
                max_date = df[column].max()
                current_date = pd.Timestamp.now()
                
                if max_date > current_date:
                    logging.warning(f"Future dates found in {column}: max date is {max_date}")
                    validation_passed = False
    
    logging.info(f"Data quality validation {'PASSED' if validation_passed else 'FAILED'}")
    return validation_passed

def create_directory_structure(config: Dict[str, Any]):
    """
    Creates the required directory structure based on configuration.
    
    Args:
        config: Configuration dictionary containing paths
    """
    paths_config = config.get('paths', {})
    
    directories_to_create = [
        'models', 'predictions', 'plots', 'reports', 'logs', 
        'evaluations', 'config_snapshots'
    ]
    
    for dir_key in directories_to_create:
        if dir_key in paths_config:
            dir_path = Path(paths_config[dir_key])
            if dir_key != 'logs':  # logs path is a file path, not directory
                dir_path.mkdir(parents=True, exist_ok=True)
            else:
                dir_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.info("Directory structure created successfully")

def save_config_snapshot(config: Dict[str, Any], output_dir: Path, run_mode: str):
    """
    Saves a snapshot of the current configuration for reproducibility.
    
    Args:
        config: Configuration dictionary
        output_dir: Directory to save the config snapshot
        run_mode: Current run mode
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_snapshot_path = output_dir / f"config_snapshot_{run_mode}_{timestamp}.yaml"
    
    with open(config_snapshot_path, 'w') as f:
        yaml.safe_dump(config, f, default_flow_style=False, indent=2)
    
    logging.info(f"Configuration snapshot saved to {config_snapshot_path}")

def get_system_info() -> Dict[str, Any]:
    """
    Collects system information for debugging and reproducibility.
    
    Returns:
        Dictionary containing system information
    """
    try:
        system_info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'cpu_count': psutil.cpu_count(),
            'memory_total_gb': round(psutil.virtual_memory().total / (1024**3), 2),
            'memory_available_gb': round(psutil.virtual_memory().available / (1024**3), 2),
            'timestamp': datetime.now().isoformat()
        }
        
        # Try to get GPU information if available
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                system_info['gpu_info'] = [{'name': gpu.name, 'memory_mb': gpu.memoryTotal} for gpu in gpus]
        except ImportError:
            system_info['gpu_info'] = "No GPU information available (GPUtil not installed)"
        
    except Exception as e:
        logging.warning(f"Could not collect complete system information: {e}")
        system_info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'timestamp': datetime.now().isoformat(),
            'error': str(e)
        }
    
    return system_info

def log_system_info():
    """Logs system information for debugging purposes."""
    system_info = get_system_info()
    logging.info("System Information:")
    for key, value in system_info.items():
        logging.info(f"  {key}: {value}")

def log_input(message: str, level: int = logging.INFO, config: Dict[str, Any] = None) -> str:
    """
    Logs a message inline (with timestamp/level) and waits for user input
    on the same line. Returns the user input as a string.
    
    Args:
        message: The prompt message to display
        level: Logging level (default: INFO)
        config: Configuration dictionary (optional, will load if not provided)
    """
    logger = logging.getLogger()
    
    # Get logging configuration with defaults
    if config is None:
        try:
            config = load_config()
        except:
            config = {}
    
    logging_config = config.get('logging', {})
    default_format = logging_config.get('format', '%(asctime)s - %(levelname)s - %(message)s')
    
    if not logger.handlers:
        # fallback if logging isn't configured yet
        logging.basicConfig(level=level, format=default_format)
        logger = logging.getLogger()

    # Build a record to format prefix (timestamp + level)
    record = logging.LogRecord(
        name=logger.name,
        level=level,
        pathname="",
        lineno=0,
        msg=message,
        args=None,
        exc_info=None,
    )
    
    # Get the formatter from the console handler to format the prompt
    console_handler = None
    file_handler = None
    
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            console_handler = handler
        elif isinstance(handler, (logging.FileHandler, logging.handlers.RotatingFileHandler)):
            file_handler = handler
    
    if console_handler:
        formatter = console_handler.formatter
    else:
        formatter = logging.Formatter(default_format)
    
    prefix = formatter.format(record).replace(message, "")

    # Print prefix + message to console, flush without newline
    sys.stdout.write(prefix + message)
    sys.stdout.flush()

    # Read user input
    choice = sys.stdin.readline().strip()
    
    # Log the complete interaction to file handler
    complete_message = f"{message}{choice}"
    if file_handler:
        # Create a new record for the complete message
        complete_record = logging.LogRecord(
            name=logger.name,
            level=level,
            pathname="",
            lineno=0,
            msg=complete_message,
            args=None,
            exc_info=None,
        )
        file_handler.emit(complete_record)
    else:
        # Fallback: if no file handler found, log normally (will duplicate in console)
        logger.log(level, complete_message)

    return choice

def _parse_log_line(line: str) -> tuple[str, str, str] or None:
    """
    Parse a log line to extract timestamp, level, and message.
    Returns (timestamp, level, message) or None if not a log line.
    """
    # Pattern to match: YYYY-MM-DD HH:MM:SS,mmm - LEVEL - message
    pattern = r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - (\w+) - (.+)$'
    match = re.match(pattern, line)
    if match:
        return match.group(1), match.group(2), match.group(3)
    return None

def _log_subprocess_output(process, logger):
    """
    Stream subprocess output and log it properly through the logging framework.
    """
    while True:
        output = process.stdout.readline()
        if output == '' and process.poll() is not None:
            break
        if output:
            line = output.strip()
            if not line:
                continue
                
            # Try to parse as a log line
            parsed = _parse_log_line(line)
            if parsed:
                timestamp, level, message = parsed
                # Log the message with the appropriate level, but let our logger handle formatting
                log_level = getattr(logging, level.upper(), logging.INFO)
                logger.log(log_level, f"{message}")
            else:
                # Not a standard log line, log as info
                logger.info(f"[Data Generator] {line}")

def ensure_raw_data_exists(config: Dict[str, Any]):
    """
    Checks if the raw data file exists. If not, offers to download it,
    with a fallback to generating it locally. Exits if data cannot be acquired.
    """
    raw_data_path = config['paths']['raw_data']
    data_generator_path = "data/raw/LTV_Data_Generator.py"
    data_url = config.get('data_sourcing', {}).get('data_url')

    if os.path.exists(raw_data_path):
        logging.info(f"Raw data found at: {raw_data_path}")
        return

    logging.warning(f"Raw data not found at '{raw_data_path}'.")
    Path(raw_data_path).parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Offer to Download
    download_succeeded = False
    if data_url:
        dwn_choice = log_input(f"Would you like to download raw data from: '{data_url}'? (y/n): ", config=config).lower()
        if dwn_choice == 'y':
            logging.info(f"Attempting to download from: '{data_url}'")
            try:
                response = requests.get(data_url, stream=True)
                response.raise_for_status()

                total_size = int(response.headers.get('content-length', 0))
                progress_bar = tqdm(total=total_size, unit='iB', unit_scale=True, desc="Downloading Data")
                with open(raw_data_path, 'wb') as file:
                    for data in response.iter_content(chunk_size=1024):
                        progress_bar.update(len(data))
                        file.write(data)
                progress_bar.close()

                if total_size != 0 and progress_bar.n != total_size:
                    raise IOError("ERROR, something went wrong during download.")
                
                logging.info("Download complete!")
                download_succeeded = True
            except requests.exceptions.RequestException as e:
                logging.error(f"Download failed: {e}.")
            except IOError as e:
                logging.error(f"File writing error: {e}. Cleaning up partial file.")
                if os.path.exists(raw_data_path):
                    os.remove(raw_data_path)
    else:
        logging.warning("No 'data_url' found in config.yaml under 'data_sourcing'. Skipping download option.")

    if download_succeeded:
        return

    # 2. Fallback to Generation or Exit
    gen_choice = log_input(f"Would you like to generate raw data locally? (y/n): ", config=config).lower()
    if gen_choice != 'y':
        logging.critical("User declined to generate data.")
        logging.critical("Raw data is required but could not be acquired. Exiting program.")
        sys.exit(1)

    logging.info(f"Running data generator script: {data_generator_path}")
    try:
        gen_params = config['data_generation']
        logging.info("Using the data_generation parameters from config.yaml:")
        for key, value in gen_params.items():
            logging.info(f"  - {key}: {value}")

        command = [
            "python", data_generator_path, 
            "--rows", str(gen_params.get('rows', 7000000)),
            "--seed", str(gen_params.get('seed', 42)),
            "--output", raw_data_path
        ]
        
        # Use streaming mode for large datasets
        if gen_params.get('rows', 7000000) > 1000000:
            command.append("--stream")
        
        # Run the subprocess and capture its output
        process = subprocess.Popen(
            command, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Stream and log output properly
        logger = logging.getLogger()
        _log_subprocess_output(process, logger)
        
        # Wait for process to complete and check return code
        return_code = process.wait()  # Use wait() instead of poll()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
        
        logging.info("Data generation complete.")
        
    except FileNotFoundError:
        logging.critical(f"Generator script '{data_generator_path}' not found. Cannot proceed.")
        logging.critical("Raw data is required but could not be acquired. Exiting program.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        logging.critical(f"Data generation script failed with exit code: {e.returncode}.")
        logging.critical("Raw data is required but could not be acquired. Exiting program.")
        sys.exit(1)
    except KeyError as e:
        logging.critical(f"Missing required key in 'data_generation' config: {e}.")
        logging.critical("Raw data is required but could not be acquired. Exiting program.")
        sys.exit(1)
    except Exception as e:
        logging.critical(f"Unexpected error during data generation: {e}.")
        logging.critical("Raw data is required but could not be acquired. Exiting program.")
        sys.exit(1)