from pathlib import Path

TEST_LABELS_DIR = Path("/home/lenovo6/Desktop/Interns/traffic-detection/dataset/labels/test")

# Swap 0 (large vehicle) <-> 1 (small vehicle)
remap = {
    "0": "1",
    "1": "0",
}

count = 0
for txt_file in TEST_LABELS_DIR.rglob("*.txt"):
    if txt_file.name.lower() == "classes.txt":
        continue
    new_lines = []
    for line in txt_file.read_text().splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        parts[0] = remap.get(parts[0], parts[0])
        new_lines.append(" ".join(parts))
    txt_file.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
    count += 1

# Remove old label cache if it exists so YOLO uses the new labels
cache_file = TEST_LABELS_DIR.with_suffix(".cache")
if cache_file.exists():
    cache_file.unlink()
    print("Deleted old test.cache")

print(f"Done! Swapped 0 <-> 1 in {count} test label files.")
