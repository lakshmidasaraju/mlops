"""Prefect orchestration of generation, splitting, feature preparation and training."""
import subprocess
import sys
from pathlib import Path
from prefect import flow, task

ROOT = Path(__file__).resolve().parent

def run_script(module):
    subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)

@task(name="Generate-synthetic-datasets")
def generate():
    run_script("src.generate_data")

@task(name="Split-data-and-create-feature-store")
def split_and_features():
    run_script("src.splitting")
    # Training persists all split-level feature-store snapshots.

@task(name="Train-evaluate-register")
def train():
    run_script("src.train")

@flow(name="Payment-Gateway-SLA-MLOps")
def payment_sla_flow():
    generate()
    split_and_features()
    train()

if __name__ == "__main__":
    payment_sla_flow()
