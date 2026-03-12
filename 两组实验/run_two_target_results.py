import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def run_script(filename: str) -> None:
    path = os.path.join(SCRIPT_DIR, filename)
    result = subprocess.run([sys.executable, path], cwd=SCRIPT_DIR)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main():
    # 1) inception + PPG augmentation
    run_script("run_inception_aug.py")
    # 2) inception + GSR auxiliary branch (GSR augmentation disabled)
    run_script("run_gsr_noaug.py")


if __name__ == "__main__":
    main()
