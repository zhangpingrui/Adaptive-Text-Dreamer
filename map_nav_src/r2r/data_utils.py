import json

import ijson


def annotation_path(anno_dir, dataset, split):
    if split == "val_train_seen":
        subset = anno_dir / f"{dataset.upper()}_val_train_seen_enc.json"
        return subset if subset.is_file() else annotation_path(anno_dir, dataset, "train")
    name = f"{dataset.upper()}_{split}"
    encoded = anno_dir / f"{name}_enc.json"
    raw = anno_dir / f"{name}.json"
    return raw if not encoded.is_file() and raw.is_file() else encoded


def construct_instrs(path, limit=None):
    """Read trajectory annotations without retaining unused token encodings."""
    instructions = []
    with path.open("rb") as file:
        for index, item in enumerate(ijson.items(file, "item", use_float=True)):
            if limit is not None and index >= limit:
                break
            path_id = item["path_id"] if "path_id" in item else item["id"]
            shared = {
                "scan": item["scan"],
                "path": item["path"],
                "heading": item.get("heading", 1.52),
                "path_id": path_id,
            }
            if "objId" in item:
                shared["objId"] = item["objId"]
            item_id = item.get("id", path_id)
            for idx, text in enumerate(item["instructions"]):
                instructions.append(dict(shared, instr_id=f"{item_id}_{idx}", instruction=text))
    if not instructions:
        raise ValueError(f"No navigation instructions found in {path}")
    return instructions


def load_obj2vps(path):
    viewpoints = {}
    with path.open() as file:
        boxes = json.load(file)
    for scan_view, objects in boxes.items():
        scan, viewpoint = scan_view.split("_")
        for object_id, object_info in objects.items():
            if object_info["visible_pos"]:
                viewpoints.setdefault(f"{scan}_{object_id}", []).append(viewpoint)
    return viewpoints
