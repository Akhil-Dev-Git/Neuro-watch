import numpy as np

def calculate_angle(a, b, c):
    """
    Calculate the angle between three points.
    a, b, c are lists or tuples: [x, y, z] or [x, y]
    b is the vertex.
    """
    a = np.array(a[:2])
    b = np.array(b[:2])
    c = np.array(c[:2])
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

def calculate_distance(a, b):
    """Calculate Euclidean distance between two points."""
    a = np.array(a[:2])
    b = np.array(b[:2])
    return np.linalg.norm(a - b)

def safe_divide(a, b):
    """Safe division to avoid divide by zero."""
    return a / b if b > 1e-8 else 0.0

def extract_advanced_features(landmarks_list):
    """
    Given a list of 33 MediaPipe landmarks,
    extracts comprehensive features for activity recognition:
    - Raw 132 coordinates (x,y,z,visibility × 33 landmarks)
    - 16 joint angles
    - 16 distances
    - 12 relative position features (hand/wrist relative to head, shoulders)
    - 8 ratio features (body proportions)
    - 6 symmetry features
    - 4 bounding box features
    """
    raw_features = []
    points = []
    
    for landmark in landmarks_list:
        raw_features.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
        points.append([landmark.x, landmark.y, landmark.z])
    
    # ── LANDMARK INDEX REFERENCE ─────────────────────────────
    # 0: Nose, 1-4: Eyes, 5-6: Ears, 7-8: Mouth corners
    # 9-10: Mouth, 11: L_Shoulder, 12: R_Shoulder
    # 13: L_Elbow, 14: R_Elbow, 15: L_Wrist, 16: R_Wrist
    # 17-22: Hands (pinky, index, thumb)
    # 23: L_Hip, 24: R_Hip, 25: L_Knee, 26: R_Knee
    # 27: L_Ankle, 28: R_Ankle, 29-32: Feet
    
    # ═══════════════════════════════════════════════════════════
    # 1. ANGLE FEATURES (16 angles)
    # ═══════════════════════════════════════════════════════════
    angles = []
    
    # Arms
    angles.append(calculate_angle(points[11], points[13], points[15]))  # Left elbow
    angles.append(calculate_angle(points[12], points[14], points[16]))  # Right elbow
    
    # Legs
    angles.append(calculate_angle(points[23], points[25], points[27]))  # Left knee
    angles.append(calculate_angle(points[24], points[26], points[28]))  # Right knee
    
    # Torso-leg
    angles.append(calculate_angle(points[11], points[23], points[25]))  # Left hip
    angles.append(calculate_angle(points[12], points[24], points[26]))  # Right hip
    
    # Head-torso alignment
    angles.append(calculate_angle(points[0], points[11], points[23]))   # Left neck-torso
    angles.append(calculate_angle(points[0], points[12], points[24]))   # Right neck-torso
    
    # Shoulder angles (arm raised?)
    angles.append(calculate_angle(points[13], points[11], points[23]))  # Left arm-to-hip
    angles.append(calculate_angle(points[14], points[12], points[24]))  # Right arm-to-hip
    
    # Wrist-elbow-shoulder (arm extension direction)
    angles.append(calculate_angle(points[15], points[13], points[11]))  # Left arm extension
    angles.append(calculate_angle(points[16], points[14], points[12]))  # Right arm extension
    
    # Full body angles
    angles.append(calculate_angle(points[11], points[23], points[27]))  # Left shoulder-hip-ankle
    angles.append(calculate_angle(points[12], points[24], points[28]))  # Right shoulder-hip-ankle
    
    # Head tilt (ear to shoulder alignment)
    angles.append(calculate_angle(points[7], points[0], points[11]))    # Head tilt left
    angles.append(calculate_angle(points[8], points[0], points[12]))    # Head tilt right
    
    # ═══════════════════════════════════════════════════════════
    # 2. DISTANCE FEATURES (16 distances)
    # ═══════════════════════════════════════════════════════════
    distances = []
    
    # Body structure
    distances.append(calculate_distance(points[11], points[12]))  # Shoulder width
    distances.append(calculate_distance(points[23], points[24]))  # Hip width
    distances.append(calculate_distance(points[11], points[23]))  # Left torso
    distances.append(calculate_distance(points[12], points[24]))  # Right torso
    distances.append(calculate_distance(points[23], points[25]))  # Left thigh
    distances.append(calculate_distance(points[24], points[26]))  # Right thigh
    distances.append(calculate_distance(points[25], points[27]))  # Left calf
    distances.append(calculate_distance(points[26], points[28]))  # Right calf

    # Hand-to-face distances (KEY for calling, eating, drinking, texting)
    distances.append(calculate_distance(points[15], points[0]))   # Left wrist to nose
    distances.append(calculate_distance(points[16], points[0]))   # Right wrist to nose
    distances.append(calculate_distance(points[15], points[7]))   # Left wrist to left ear
    distances.append(calculate_distance(points[16], points[8]))   # Right wrist to right ear
    
    # Hand-to-body distances
    distances.append(calculate_distance(points[15], points[23]))  # Left wrist to left hip
    distances.append(calculate_distance(points[16], points[24]))  # Right wrist to right hip
    distances.append(calculate_distance(points[15], points[16]))  # Distance between wrists 
    distances.append(calculate_distance(points[27], points[28]))  # Distance between ankles
    
    # ═══════════════════════════════════════════════════════════
    # 3. RELATIVE POSITION FEATURES (12 features)
    # ═══════════════════════════════════════════════════════════
    # These capture WHERE hands are relative to key body parts
    relative = []
    
    # Mid-shoulder point as reference
    mid_shoulder_x = (points[11][0] + points[12][0]) / 2
    mid_shoulder_y = (points[11][1] + points[12][1]) / 2
    mid_hip_x = (points[23][0] + points[24][0]) / 2
    mid_hip_y = (points[23][1] + points[24][1]) / 2
    
    # Left wrist position relative to shoulder center (normalized)
    torso_len = calculate_distance(
        [mid_shoulder_x, mid_shoulder_y], [mid_hip_x, mid_hip_y]
    )
    if torso_len < 1e-8:
        torso_len = 1.0
    
    relative.append((points[15][0] - mid_shoulder_x) / torso_len)  # L wrist X offset
    relative.append((points[15][1] - mid_shoulder_y) / torso_len)  # L wrist Y offset
    relative.append((points[16][0] - mid_shoulder_x) / torso_len)  # R wrist X offset
    relative.append((points[16][1] - mid_shoulder_y) / torso_len)  # R wrist Y offset
    
    # Hand height relative to nose (negative = above nose)
    relative.append((points[15][1] - points[0][1]) / torso_len)  # L wrist vs nose Y
    relative.append((points[16][1] - points[0][1]) / torso_len)  # R wrist vs nose Y
    
    # Elbow position relative to shoulder (arm raised or down)
    relative.append((points[13][1] - points[11][1]) / torso_len)  # L elbow vs L shoulder Y
    relative.append((points[14][1] - points[12][1]) / torso_len)  # R elbow vs R shoulder Y
    
    # Knee height relative to hip (sitting vs standing)
    relative.append((points[25][1] - points[23][1]) / torso_len)  # L knee vs L hip Y
    relative.append((points[26][1] - points[24][1]) / torso_len)  # R knee vs R hip Y
    
    # Head forward tilt (nose Z relative to shoulders)
    relative.append(points[0][2] - (points[11][2] + points[12][2]) / 2)  # Nose Z offset
    
    # Spine curvature (mid-shoulder to mid-hip angle from vertical)
    spine_angle = np.arctan2(
        mid_shoulder_x - mid_hip_x, 
        mid_hip_y - mid_shoulder_y  # Y is inverted in image coords
    ) * 180.0 / np.pi
    relative.append(spine_angle)
    
    # ═══════════════════════════════════════════════════════════
    # 4. RATIO FEATURES (8 features)
    # ═══════════════════════════════════════════════════════════
    ratios = []
    
    shoulder_w = calculate_distance(points[11], points[12])
    hip_w = calculate_distance(points[23], points[24])
    
    ratios.append(safe_divide(shoulder_w, torso_len))           # Shoulder-to-torso ratio
    ratios.append(safe_divide(hip_w, torso_len))                # Hip-to-torso ratio
    ratios.append(safe_divide(shoulder_w, hip_w))               # Shoulder-to-hip ratio
    
    l_arm = calculate_distance(points[11], points[15])          # Full left arm span
    r_arm = calculate_distance(points[12], points[16])          # Full right arm span
    ratios.append(safe_divide(l_arm, torso_len))                # Left arm-to-torso
    ratios.append(safe_divide(r_arm, torso_len))                # Right arm-to-torso
    
    l_leg = calculate_distance(points[23], points[27])          # Full left leg
    r_leg = calculate_distance(points[24], points[28])          # Full right leg
    ratios.append(safe_divide(l_leg, torso_len))                # Left leg-to-torso
    ratios.append(safe_divide(r_leg, torso_len))                # Right leg-to-torso
    
    # Arms apart ratio (hands close = phone/laptop, hands apart = dancing/fighting)
    wrist_dist = calculate_distance(points[15], points[16])
    ratios.append(safe_divide(wrist_dist, shoulder_w))          # Wrist spread ratio
    
    # ═══════════════════════════════════════════════════════════
    # 5. SYMMETRY FEATURES (6 features)
    # ═══════════════════════════════════════════════════════════
    symmetry = []
    
    # Arm angle symmetry (same = resting, different = one arm raised)
    symmetry.append(abs(angles[0] - angles[1]))   # Elbow angle diff
    symmetry.append(abs(angles[8] - angles[9]))    # Arm-to-hip angle diff
    
    # Leg symmetry
    symmetry.append(abs(angles[2] - angles[3]))    # Knee angle diff
    symmetry.append(abs(angles[4] - angles[5]))    # Hip angle diff
    
    # Wrist height symmetry  
    symmetry.append(abs(points[15][1] - points[16][1]))  # Wrist Y diff
    symmetry.append(abs(points[15][0] - points[16][0]))  # Wrist X diff
    
    # ═══════════════════════════════════════════════════════════
    # 6. BOUNDING BOX FEATURES (4 features)
    # ═══════════════════════════════════════════════════════════
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    
    bbox_w = max(xs) - min(xs)
    bbox_h = max(ys) - min(ys)
    bbox = []
    bbox.append(bbox_w)                                    # Pose width
    bbox.append(bbox_h)                                    # Pose height
    bbox.append(safe_divide(bbox_w, bbox_h))               # Aspect ratio
    bbox.append(bbox_w * bbox_h)                           # Area (spread indicator)
    
    # ═══════════════════════════════════════════════════════════
    # 7. EATING vs DRINKING FEATURES (10 features)
    #    Key insight: drinking tilts head back, hand more vertical
    #    Eating keeps head level, hand approaches more horizontally
    # ═══════════════════════════════════════════════════════════
    eat_drink = []
    
    # Head tilt angle (nose-to-neck vertical angle)
    # Drinking = larger negative (head tilted back), Eating = near 0
    neck_mid = [(points[11][0]+points[12][0])/2, (points[11][1]+points[12][1])/2]
    head_tilt_rad = np.arctan2(points[0][1] - neck_mid[1], points[0][0] - neck_mid[0])
    eat_drink.append(head_tilt_rad * 180.0 / np.pi)  # head_tilt_angle
    
    # Wrist approach angle to nose (vertical vs horizontal)
    # Drinking: wrist below nose, approaching vertically (angle near 90)
    # Eating: wrist in front, more horizontal approach
    for wrist_idx in [15, 16]:
        dx = points[wrist_idx][0] - points[0][0]
        dy = points[wrist_idx][1] - points[0][1]
        approach_angle = np.arctan2(abs(dy), abs(dx)) * 180.0 / np.pi
        eat_drink.append(approach_angle)  # wrist_approach_angle_l/r
    
    # Wrist height relative to chin (mouth area ~ index 9,10)
    # For eating/drinking the wrist is near mouth height
    mouth_y = (points[9][1] + points[10][1]) / 2
    eat_drink.append((points[15][1] - mouth_y) / torso_len)  # l_wrist_vs_mouth
    eat_drink.append((points[16][1] - mouth_y) / torso_len)  # r_wrist_vs_mouth
    
    # Elbow elevation (high elbow = drinking glass, low elbow = eating from plate)
    eat_drink.append((points[13][1] - points[11][1]) / torso_len)  # l_elbow_elevation
    eat_drink.append((points[14][1] - points[12][1]) / torso_len)  # r_elbow_elevation
    
    # Hand-to-ear distance ratio (calling = very close, eating/drinking = further)
    l_ear_dist = calculate_distance(points[15], points[7])
    r_ear_dist = calculate_distance(points[16], points[8])
    eat_drink.append(safe_divide(l_ear_dist, torso_len))   # l_hand_ear_ratio
    eat_drink.append(safe_divide(r_ear_dist, torso_len))   # r_hand_ear_ratio
    
    # ═══════════════════════════════════════════════════════════
    # 8. ADVANCED BODY POSE FEATURES (10 features)
    #    For distinguishing sitting/standing/cycling/fighting etc.
    # ═══════════════════════════════════════════════════════════
    advanced = []
    
    # Vertical body span (nose to ankle, normalized)
    nose_to_ankle = calculate_distance(points[0], points[27])
    advanced.append(safe_divide(nose_to_ankle, torso_len))   # body_extension
    
    # Center of mass estimate (average of all key joints Y)
    key_ys = [points[i][1] for i in [0, 11, 12, 23, 24, 25, 26, 27, 28]]
    com_y = np.mean(key_ys)
    advanced.append((com_y - points[0][1]) / torso_len)   # center_of_mass_y
    
    # Arm spread (both arms wide = dancing/fighting, close = phone/laptop)  
    l_hand_center_x = abs(points[15][0] - mid_shoulder_x)
    r_hand_center_x = abs(points[16][0] - mid_shoulder_x)
    advanced.append((l_hand_center_x + r_hand_center_x) / torso_len)  # total_arm_spread
    
    # Both hands above shoulders? (clapping, fighting overhead)
    l_above = 1.0 if points[15][1] < points[11][1] else 0.0
    r_above = 1.0 if points[16][1] < points[12][1] else 0.0
    advanced.append(l_above)  # l_hand_above_shoulder
    advanced.append(r_above)  # r_hand_above_shoulder
    
    # Knee bend ratio (standing vs sitting vs cycling)
    l_knee_bend = safe_divide(
        calculate_distance(points[23], points[25]),
        calculate_distance(points[25], points[27])
    )
    r_knee_bend = safe_divide(
        calculate_distance(points[24], points[26]),
        calculate_distance(points[26], points[28])
    )
    advanced.append(l_knee_bend)  # l_knee_bend_ratio
    advanced.append(r_knee_bend)  # r_knee_bend_ratio
    
    # Foot spread (wide = fighting stance, narrow = standing)
    advanced.append(safe_divide(
        calculate_distance(points[27], points[28]), shoulder_w
    ))  # foot_spread_ratio
    
    # Upper body lean (for cycling, sleeping)
    upper_lean = (mid_shoulder_x - mid_hip_x) / torso_len if torso_len > 1e-8 else 0
    advanced.append(upper_lean)  # upper_body_lean
    
    return raw_features + angles + distances + relative + ratios + symmetry + bbox + eat_drink + advanced


def get_feature_names():
    """Returns the names of the features generated by extract_advanced_features."""
    names = []
    
    # Raw landmark features (132)
    for i in range(33):
        names.extend([f"x_{i}", f"y_{i}", f"z_{i}", f"v_{i}"])
    
    # Angle names (16)
    angle_names = [
        "angle_left_elbow", "angle_right_elbow",
        "angle_left_knee", "angle_right_knee",
        "angle_left_hip", "angle_right_hip",
        "angle_left_neck_torso", "angle_right_neck_torso",
        "angle_left_arm_hip", "angle_right_arm_hip",
        "angle_left_arm_ext", "angle_right_arm_ext",
        "angle_left_full_body", "angle_right_full_body",
        "angle_head_tilt_left", "angle_head_tilt_right",
    ]
    names.extend(angle_names)
    
    # Distance names (16)
    dist_names = [
        "dist_shoulder_width", "dist_hip_width",
        "dist_left_torso", "dist_right_torso",
        "dist_left_thigh", "dist_right_thigh",
        "dist_left_calf", "dist_right_calf",
        "dist_lwrist_nose", "dist_rwrist_nose",
        "dist_lwrist_lear", "dist_rwrist_rear",
        "dist_lwrist_lhip", "dist_rwrist_rhip",
        "dist_between_wrists", "dist_between_ankles",
    ]
    names.extend(dist_names)
    
    # Relative position names (12)
    rel_names = [
        "rel_lwrist_x", "rel_lwrist_y",
        "rel_rwrist_x", "rel_rwrist_y",
        "rel_lwrist_vs_nose_y", "rel_rwrist_vs_nose_y",
        "rel_lelbow_vs_lshoulder_y", "rel_relbow_vs_rshoulder_y",
        "rel_lknee_vs_lhip_y", "rel_rknee_vs_rhip_y",
        "rel_nose_z_offset", "rel_spine_angle",
    ]
    names.extend(rel_names)
    
    # Ratio names (8)
    ratio_names = [
        "ratio_shoulder_torso", "ratio_hip_torso",
        "ratio_shoulder_hip", "ratio_larm_torso",
        "ratio_rarm_torso", "ratio_lleg_torso",
        "ratio_rleg_torso", "ratio_wrist_spread",
    ]
    names.extend(ratio_names)
    
    # Symmetry names (6)
    sym_names = [
        "sym_elbow_angle", "sym_arm_hip_angle",
        "sym_knee_angle", "sym_hip_angle",
        "sym_wrist_y", "sym_wrist_x",
    ]
    names.extend(sym_names)
    
    # Bounding box names (4)
    bbox_names = [
        "bbox_width", "bbox_height",
        "bbox_aspect_ratio", "bbox_area",
    ]
    names.extend(bbox_names)
    
    # Eating/Drinking discriminative names (10)
    ed_names = [
        "head_tilt_angle",
        "wrist_approach_angle_l", "wrist_approach_angle_r",
        "l_wrist_vs_mouth", "r_wrist_vs_mouth",
        "l_elbow_elevation", "r_elbow_elevation",
        "l_hand_ear_ratio", "r_hand_ear_ratio",
    ]
    names.extend(ed_names)
    
    # Advanced body pose names (10)
    adv_names = [
        "body_extension", "center_of_mass_y",
        "total_arm_spread",
        "l_hand_above_shoulder", "r_hand_above_shoulder",
        "l_knee_bend_ratio", "r_knee_bend_ratio",
        "foot_spread_ratio", "upper_body_lean",
    ]
    names.extend(adv_names)
    
    return names

