

from __future__ import annotations

import argparse
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
GIS_DATA_DIR = ROOT / "data" / "gis"
GIS_SHAPEFILE = GIS_DATA_DIR / "gadm41_RUS_2.shp"

GADM_RUS_ZIP = "https://geodata.ucdavis.edu/gadm/gadm4.1/shp/gadm41_RUS_shp.zip"
SHAPE_PREFIX = "gadm41_RUS_2"
REQUIRED_EXTS = (".shp", ".shx", ".dbf", ".prj")

def shapefile_complete() -> bool:
    stem = GIS_SHAPEFILE.stem
    return all((GIS_DATA_DIR / f"{stem}{ext}").is_file() for ext in REQUIRED_EXTS)

def _clear_partial() -> None:
    stem = GIS_SHAPEFILE.stem
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        path = GIS_DATA_DIR / f"{stem}{ext}"
        if path.is_file():
            path.unlink()
            print(f"  удалён: {path.name}")

def download(*, force: bool = False) -> None:
    GIS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if shapefile_complete() and not force:
        print(f"Shapefile полный: {GIS_SHAPEFILE}")
        return

    if GIS_SHAPEFILE.is_file() or (GIS_DATA_DIR / f"{GIS_SHAPEFILE.stem}.shx").exists():
        print("Неполный shapefile — перекачиваем…")
        _clear_partial()

        print(f"Скачивание {GADM_RUS_ZIP} …")
        with urlopen(GADM_RUS_ZIP, timeout=300) as resp:
            data = resp.read()

            print("Распаковка…")
            extracted: list[str] = []
            with zipfile.ZipFile(BytesIO(data)) as zf:
                for name in zf.namelist():
                    base = Path(name).name
                    if not base.startswith(SHAPE_PREFIX):
                        continue
                    target = GIS_DATA_DIR / base
                    target.write_bytes(zf.read(name))
                    extracted.append(base)
                    print(f"  → {base}")

                    if not shapefile_complete():
                        missing = [
                        f"{GIS_SHAPEFILE.stem}{ext}"
                        for ext in REQUIRED_EXTS
                        if not (GIS_DATA_DIR / f"{GIS_SHAPEFILE.stem}{ext}").is_file()
                        ]
                        raise SystemExit(f"Не хватает файлов: {', '.join(missing)}")

                    print(f"Готово ({len(extracted)} файлов): {GIS_DATA_DIR}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать GADM shapefile районов РФ")
    parser.add_argument("--force", action="store_true", help="Перекачать даже если файлы есть")
    args = parser.parse_args()
    download(force=args.force)

    if __name__ == "__main__":
        main()
