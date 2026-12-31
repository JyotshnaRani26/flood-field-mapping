"""Download only Sen1Floods11 v1.1 hand-labelled S1 chips, labels, and official splits."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

GCS_API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
GCS_DL = "https://storage.googleapis.com/sen1floods11"

SPLITS = [
    "v1.1/splits/flood_handlabeled/flood_train_data.csv",
    "v1.1/splits/flood_handlabeled/flood_valid_data.csv",
    "v1.1/splits/flood_handlabeled/flood_test_data.csv",
    "v1.1/splits/flood_handlabeled/flood_bolivia_data.csv",
]

PREFIXES = [
    ("v1.1/data/flood_events/HandLabeled/S1Hand/", "S1Hand"),
    ("v1.1/data/flood_events/HandLabeled/LabelHand/", "LabelHand"),
]


def list_objects(prefix: str) -> list[str]:
    """List all object names under a GCS prefix."""
    names = []
    params = {"prefix": prefix, "maxResults": 1000}
    while True:
        r = requests.get(GCS_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        for item in data.get("items", []):
            name = item["name"]
            if not name.endswith("/"):
                names.append(name)
        token = data.get("nextPageToken")
        if not token:
            break
        params["pageToken"] = token
    return names


_SESSION = requests.Session()


def download_file(obj_name: str, dest_path: Path, retries: int = 3) -> bool:
    """Download a single GCS object if not already present."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            r = _SESSION.get(f"{GCS_DL}/{obj_name}", timeout=(10, 15))
            r.raise_for_status()
            dest_path.write_bytes(r.content)
            return True
        except requests.RequestException:
            if attempt == retries - 1:
                raise
    return False


def main(out_root: Path = Path("data/sen1floods11")) -> None:
    splits_dir = out_root / "splits"
    for sp in SPLITS:
        download_file(sp, splits_dir / Path(sp).name)
    print(f"Downloaded {len(SPLITS)} split CSVs to {splits_dir}")

    tasks: list[tuple[str, Path]] = []
    for prefix, sub in PREFIXES:
        objs = list_objects(prefix)
        for obj in objs:
            tasks.append((obj, out_root / sub / Path(obj).name))

    downloaded = 0
    done = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(download_file, obj, dst) for obj, dst in tasks]
        for fut in as_completed(futs):
            done += 1
            if fut.result():
                downloaded += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"Progress: {done}/{len(tasks)} ({downloaded} new)", flush=True)

    print(f"Sen1Floods11 S1Hand+LabelHand ready: {len(tasks)} total files ({downloaded} newly downloaded).")


if __name__ == "__main__":
    main()
