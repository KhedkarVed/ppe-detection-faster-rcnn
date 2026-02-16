
def evaluate_image(detections, margin=0.05):
    """
    Evaluates PPE compliance for one image.
    Resolves class conflicts using confidence comparison.
    """

    # Collect scores
    helmet_scores = [d["score"] for d in detections if d["label"] == "helmet"]
    no_helmet_scores = [d["score"] for d in detections if d["label"] == "No helmet"]

    vest_scores = [d["score"] for d in detections if d["label"] == "vest"]
    no_vest_scores = [d["score"] for d in detections if d["label"] == "No vest"]

    person_scores = [d["score"] for d in detections if d["label"] == "Person"]

    # Highest confidence for each class
    helmet_conf = max(helmet_scores) if helmet_scores else 0
    no_helmet_conf = max(no_helmet_scores) if no_helmet_scores else 0

    vest_conf = max(vest_scores) if vest_scores else 0
    no_vest_conf = max(no_vest_scores) if no_vest_scores else 0

    num_persons = len(person_scores)

    # Resolve helmet conflict
    if helmet_conf == 0 and no_helmet_conf == 0:
        helmet_present = False
    else:
        helmet_present = helmet_conf > (no_helmet_conf - margin)

    # Resolve vest conflict
    if vest_conf == 0 and no_vest_conf == 0:
        vest_present = False
    else:
        vest_present = vest_conf > (no_vest_conf - margin)

    # Final Eligibility Decision
    if helmet_present and vest_present:
        eligible = "YES"
        reason = "All required PPE worn"
    else:
        eligible = "NO"
        missing = []
        if not helmet_present:
            missing.append("Helmet")
        if not vest_present:
            missing.append("Vest")
        reason = "Missing: " + ", ".join(missing)

    return {
        "Persons Detected": num_persons,
        "Helmet Confidence": round(helmet_conf, 3),
        "No Helmet Confidence": round(no_helmet_conf, 3),
        "Vest Confidence": round(vest_conf, 3),
        "No Vest Confidence": round(no_vest_conf, 3),
        "Eligible": eligible,
        "Reason": reason
    }