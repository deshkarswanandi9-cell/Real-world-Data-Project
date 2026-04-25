import os
from loguru import logger
import subprocess
import sys

def run_step(script_name):
    logger.info(f"Running {script_name}...")
    result = subprocess.run([sys.executable, script_name], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Error running {script_name}:\n{result.stderr}")
        return False
    logger.info(f"Finished {script_name}.\n{result.stdout}")
    return True

def main():
    logger.info("Starting Stock Market Data Science Project Pipeline")
    
    steps = [
        "src/ingest.py",
        "src/clean.py",
        "src/visualise.py",
        "src/features.py",
        "src/models.py",
        "src/evaluate.py",
        "src/report.py"
    ]
    
    for step in steps:
        if not run_step(step):
            logger.error(f"Pipeline failed at step: {step}")
            sys.exit(1)
            
    logger.info("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
