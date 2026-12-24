import argparse
import os
import shutil
import tempfile
import urllib.request
import zipfile

SAMPLE_ZIP_URL = (
    "https://github.com/Saatwikraj/adaptive-traffic-signal-yolo/"
    "releases/download/v1.0.0/sample_videos.zip"
)
EXPECTED_FILES = ["lane1.mp4", "lane2.mp4", "lane3.mp4", "lane4.mp4"]


def download_sample_videos(assets_dir="assets", force=False):
    """Download and extract the 4 sample lane videos from the GitHub release."""
    os.makedirs(assets_dir, exist_ok=True)

    missing = [
        name
        for name in EXPECTED_FILES
        if force or not os.path.exists(os.path.join(assets_dir, name))
    ]
    if not missing:
        print(f"[INFO] All 4 sample videos already exist in '{assets_dir}/'.")
        return True

    print(f"[INFO] Downloading sample videos from {SAMPLE_ZIP_URL} ...")
    req = urllib.request.Request(
        SAMPLE_ZIP_URL,
        headers={"User-Agent": "adaptive-traffic-signal-yolo-downloader"},
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = os.path.join(tmp_dir, "sample_videos.zip")
        with urllib.request.urlopen(req) as response, open(zip_path, "wb") as out:
            shutil.copyfileobj(response, out)

        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                filename = os.path.basename(member.filename)
                if filename in EXPECTED_FILES:
                    dest_path = os.path.join(assets_dir, filename)
                    with zf.open(member) as src, open(dest_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
                    print(f"[INFO] Saved '{dest_path}'")

    if extracted != len(EXPECTED_FILES):
        print(
            f"[WARNING] Expected {len(EXPECTED_FILES)} videos, extracted {extracted}."
        )
        return False

    print("[INFO] Sample videos are ready. Run 'python main.py' to start.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download sample lane video clips into the assets/ folder."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing lane video clips",
    )
    args = parser.parse_args()
    download_sample_videos(force=args.force)


if __name__ == "__main__":
    main()