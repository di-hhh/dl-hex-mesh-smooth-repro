"""Fixed entity split manifest; group variants before constructing any samples."""

from collections import Counter


def assign(paths, groups):
    seen = set()
    plan = []
    for path in sorted(paths):
        name = path.stem.removesuffix("_out")
        entity = name.removesuffix("_stresstest")
        entry = groups[entity]
        plan.append(
            {"name": name, "entity": entity, "split": entry["split"], "kind": entry["type"]}
        )
        seen.add(entity)
    if seen != set(groups):
        raise ValueError(f"Missing geometries: {set(groups) - seen}")
    validate(plan)
    return plan


def validate(plan):
    owners = {}
    names = set()
    for entry in plan:
        name, entity, split = entry["name"], entry["entity"], entry["split"]
        if name in names or owners.setdefault(entity, split) != split:
            raise ValueError(f"Duplicate mesh or split leakage: {name}")
        names.add(name)
    if set(owners.values()) != {"train", "val", "test"}:
        raise ValueError("Expected non-empty train, val and test")
    return dict(Counter(owners.values()))
