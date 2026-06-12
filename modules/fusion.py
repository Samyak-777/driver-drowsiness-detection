def compute_drowsiness(EAR, yawn, head_pose, head_pose_threshold=50.0):
    """
    Fusion Logic (Brain of System).
    Combines EAR, CNN yawn detection, and head pitch estimate into a single score.
    """
    score = 0.0

    if EAR > 0 and EAR < 0.25:
        score += 0.5

    if yawn:
        score += 0.3

    if abs(head_pose) > head_pose_threshold:
        score += 0.2

    return score
