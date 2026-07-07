from pathlib import Path


def create_project_dirs(*dirs: Path):
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def print_section(title: str):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)