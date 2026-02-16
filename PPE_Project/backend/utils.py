def get_head_region(box):
    """
    Top 30% of person bounding box
    """
    x1, y1, x2, y2 = box
    height = y2 - y1
    head_y2 = int(y1 + 0.3 * height)
    return [x1, y1, x2, head_y2]


def get_torso_region(box):
    """
    Middle 40%–80% of person bounding box
    """
    x1, y1, x2, y2 = box
    height = y2 - y1
    torso_y1 = int(y1 + 0.4 * height)
    torso_y2 = int(y1 + 0.8 * height)
    return [x1, torso_y1, x2, torso_y2]


def iou(boxA, boxB):
    """
    Intersection over Union
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = boxAArea + boxBArea - interArea

    if union == 0:
        return 0

    return interArea / union