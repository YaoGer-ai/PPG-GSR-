import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_SCRIPT = os.path.join(SCRIPT_DIR, "train.py")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "checkpoints")

SHARED_ARGS = {
    "n_classes": 3,
    "n_folds": 4,
    "val_ratio": 0.2,
    "epochs": 80,
    "lr": 0.0005,
    "batch_size": 2,
    "weight_decay": 0.0001,
    "patience": 12,
    "seed": 999,
    "data_dir": r"E:\GraduateProject\Wav2SleepPPG__more\dreamt\data",
    "save_dir": RESULTS_DIR,
}


def main():
    cmd = [
        sys.executable,
        TRAIN_SCRIPT,
        "--variant", "inception_gsr",
        "--use_augmentation", "1",
        "--use_gsr", "1",
        "--disable_gsr_aug",
        "--run_label", "inception_no_gsr_aug_3cls",
    ]

    for key, value in SHARED_ARGS.items():
        cmd.extend([f"--{key}", str(value)])

    print("Running: inception_no_gsr_aug_3cls")
    result = subprocess.run(cmd, cwd=SCRIPT_DIR)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
