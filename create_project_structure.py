from pathlib import Path

#Project root directory
project_dir = Path(__file__).resolve().parent

#List of required directories
folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "models",
    "reports",
    "tests"
]

#create directories
for folder in folders:
    folder_path = project_dir/folder
    folder_path.mkdir(
        parents=True,
        exist_ok=True
    )
    print("Created:", folder_path)
print("Project structure created successfully!")