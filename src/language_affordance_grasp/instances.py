"""Instance identity is independent of object class and physical size role."""

SINGLE_OBJECTS = ["wide_mouth_bottle", "beaker", "dropper"]
DUAL_OBJECTS = ["wide_mouth_bottle", "beaker", "dropper_a", "dropper_b"]
CLASS_AFFORDANCES = {
    "wide_mouth_bottle": ["stopper", "body_grasp"],
    "beaker": ["mouth"],
    "dropper": ["bulb"],
}
INSTANCE_CLASSES = {name: name for name in SINGLE_OBJECTS} | {
    "dropper_a": "dropper",
    "dropper_b": "dropper",
}
INSTANCE_SEEDS = {
    "wide_mouth_bottle": 44,
    "beaker": 43,
    "dropper": 42,
    "dropper_a": 42,
    "dropper_b": 41,
}
DEFAULT_MINIMUM_DROPPER_SIZE_RATIO = 1.10
MODEL_TRANSFORM_CONVENTION = "p_world = T_world_object @ [scale * p_object, 1]"


def object_class(instance_id):
    return INSTANCE_CLASSES[instance_id]


def affordances_for(objects):
    return {name: list(CLASS_AFFORDANCES[object_class(name)]) for name in objects}


def region_pairs(objects):
    return tuple(
        (name, part)
        for name, parts in affordances_for(objects).items()
        for part in parts
    )


def region_argument(instance_id, region):
    """Preserve historical standalone export argument names."""
    if instance_id == "wide_mouth_bottle":
        return region
    if instance_id == "beaker":
        return "beaker_mouth"
    return "bulb" if instance_id == "dropper" else instance_id + "_bulb"


def scene_name(objects):
    return (
        "four_object_scene_world"
        if list(objects) == DUAL_OBJECTS
        else "three_object_scene_world"
    )
