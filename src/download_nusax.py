"""Download official NusaX sentiment CSV splits (CC BY-SA 4.0)."""
import argparse
import os
import urllib.request
import yaml


def download_nusax(config_path: str, output_dir: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_url = cfg["dataset"]["base_url"].rstrip("/")
    iso_to_folder = cfg["dataset"]["iso_to_folder"]

    for iso, folder in iso_to_folder.items():
        lang_dir = os.path.join(output_dir, folder)
        os.makedirs(lang_dir, exist_ok=True)
        for split in ("train", "valid", "test"):
            url = f"{base_url}/{folder}/{split}.csv"
            dst = os.path.join(lang_dir, f"{split}.csv")
            if os.path.exists(dst):
                print(f"[SKIP] {dst} already exists")
                continue
            print(f"[GET]  {url} -> {dst}")
            urllib.request.urlretrieve(url, dst)

    print(f"Done. Official NusaX splits saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download official NusaX sentiment splits.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--output_dir", default="data/nusax")
    args = parser.parse_args()
    download_nusax(args.config, args.output_dir)
