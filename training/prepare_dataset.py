"""Fusionne plusieurs jeux YOLO en un seul jeu à classes unifiées.

Chaque source est un dossier YOLO (images/ + labels/, ou train/valid/test
façon Roboflow) accompagné d'un data.yaml donnant ses noms de classes. Les
classes sont renommées vers {person, backpack, handbag, suitcase} grâce à
la table ALIASES ; les autres sont ignorées. Le tout est re-réparti en
train / val / test (80 / 10 / 10) de façon déterministe.

    python training/prepare_dataset.py --sources datasets/raw/NewLuggageDataset datasets/raw/kaggle_suitcase \
        --out datasets/luggage
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import yaml

TARGET = ["person", "backpack", "handbag", "suitcase"]
ALIASES = {
    "person": "person", "people": "person", "pedestrian": "person", "human": "person",
    "backpack": "backpack", "back_pack": "backpack", "rucksack": "backpack",
    "handbag": "handbag", "hand_bag": "handbag", "bag": "handbag", "purse": "handbag",
    "suitcase": "suitcase", "luggage": "suitcase", "trolley": "suitcase", "baggage": "suitcase",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def source_names(src: Path) -> list[str]:
    for cand in [src / "data.yaml", *src.glob("*.yaml")]:
        if cand.exists():
            names = yaml.safe_load(cand.read_text(encoding="utf-8")).get("names")
            if isinstance(names, dict):
                return [names[k] for k in sorted(names)]
            if names:
                return list(names)
    raise FileNotFoundError(f"Pas de data.yaml avec 'names' dans {src}")


def split_of(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out", default="datasets/luggage")
    args = ap.parse_args()
    out = Path(args.out)
    counts = {c: 0 for c in TARGET}
    n_img = 0
    for src in map(Path, args.sources):
        names = source_names(src)
        remap = {i: TARGET.index(ALIASES[n.lower()]) for i, n in enumerate(names) if n.lower() in ALIASES}
        print(f"{src.name}: {names} -> {[TARGET[v] for v in remap.values()]}")
        for img in src.rglob("*"):
            if img.suffix.lower() not in IMG_EXT:
                continue
            # cherche le .txt correspondant (images/ → labels/)
            parts = list(img.parts)
            if "images" in parts:
                parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
            lbl = Path(*parts).with_suffix(".txt")
            if not lbl.exists():
                continue
            lines = []
            for line in lbl.read_text().splitlines():
                vals = line.split()
                if len(vals) >= 5 and int(vals[0]) in remap:
                    c = remap[int(vals[0])]
                    lines.append(" ".join([str(c)] + vals[1:5]))
                    counts[TARGET[c]] += 1
            if not lines:
                continue
            key = f"{src.name}_{img.stem}"
            sp = split_of(key)
            (out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
            shutil.copy(img, out / "images" / sp / f"{key}{img.suffix}")
            (out / "labels" / sp / f"{key}.txt").write_text("\n".join(lines))
            n_img += 1
    print(f"{n_img} images — instances : {counts}")
    write_data_yaml(out, counts)


def write_data_yaml(out: Path, counts: dict[str, int]) -> None:
    """Écrit out/data.yaml (chemin absolu) avec les seules classes présentes.

    Une classe sans aucune instance (ex. person dans LuggageDataset v6i) est
    retirée et les identifiants sont renumérotés : le modèle n'apprend pas à
    « ne jamais voir » de personnes, et le pipeline sait alors adjoindre le
    modèle COCO pour les détecter.
    """
    present = [c for c in TARGET if counts[c] > 0]
    new_id = {TARGET.index(c): i for i, c in enumerate(present)}
    if len(present) < len(TARGET):
        for lbl in out.glob("labels/*/*.txt"):
            rows = [line.split() for line in lbl.read_text().splitlines() if line.strip()]
            lbl.write_text("\n".join(" ".join([str(new_id[int(r[0])])] + r[1:]) for r in rows))
    splits = {sp: f"images/{sp}" for sp in ("train", "val", "test") if (out / "images" / sp).exists()}
    splits.setdefault("val", splits.get("test", "images/train"))  # Ultralytics exige un val
    data = {"path": str(out.resolve()), **splits, "names": dict(enumerate(present))}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{out / 'data.yaml'} : classes {present}")


if __name__ == "__main__":
    main()
