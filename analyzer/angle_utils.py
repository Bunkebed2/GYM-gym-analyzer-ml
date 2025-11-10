"""
Utility functions for computing joint angles from keypoints
"""

import math

def vector(point_a, point_b):
    """Calculate vector from point A to point B"""
    return (
        point_b['x'] - point_a['x'],
        point_b['y'] - point_a['y']
    )

def angle_between_vectors(v1, v2):
    """
    Calculate angle in degrees between two vectors
    
    Args:
        v1: tuple (x, y) - first vector
        v2: tuple (x, y) - second vector
        
    Returns:
        Angle in degrees (0-180)
    """
    # Calculate dot product
    dot_product = v1[0] * v2[0] + v1[1] * v2[1]
    
    # Calculate magnitudes
    mag_v1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag_v2 = math.sqrt(v2[0]**2 + v2[1]**2)
    
    # Avoid division by zero
    if mag_v1 == 0 or mag_v2 == 0:
        return 0.0
    
    # Calculate cosine of angle
    cos_angle = dot_product / (mag_v1 * mag_v2)
    
    # Clamp to valid range for acos
    cos_angle = max(-1.0, min(1.0, cos_angle))
    
    # Calculate angle in radians and convert to degrees
    angle_rad = math.acos(cos_angle)
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg

def compute_joint_angle(joint, point_a, point_b):
    """
    Compute angle at a joint formed by three points
    
    Args:
        joint: dict with x, y - the joint point (middle point)
        point_a: dict with x, y - first endpoint
        point_b: dict with x, y - second endpoint
        
    Returns:
        Angle in degrees at the joint
    """
    # Create vectors from joint to each endpoint
    v1 = vector(joint, point_a)
    v2 = vector(joint, point_b)
    
    return angle_between_vectors(v1, v2)

def compute_joint_angles(keypoints):
    """
    Compute all relevant joint angles from pose keypoints
    
    Args:
        keypoints: List of dicts with "name", "x", "y" keys
        
    Returns:
        Dictionary of joint angles: {"joint_name": angle_degrees}
    """
    # Convert list to dictionary for easy lookup
    kp_dict = {kp['name']: kp for kp in keypoints}
    
    angles = {}
    
    # Left elbow angle (shoulder -> elbow <- wrist)
    if all(k in kp_dict for k in ['left_shoulder', 'left_elbow', 'left_wrist']):
        angles['left_elbow'] = compute_joint_angle(
            kp_dict['left_elbow'],
            kp_dict['left_shoulder'],
            kp_dict['left_wrist']
        )
    
    # Right elbow angle (shoulder -> elbow <- wrist)
    if all(k in kp_dict for k in ['right_shoulder', 'right_elbow', 'right_wrist']):
        angles['right_elbow'] = compute_joint_angle(
            kp_dict['right_elbow'],
            kp_dict['right_shoulder'],
            kp_dict['right_wrist']
        )
    
    # Left shoulder angle (elbow -> shoulder <- hip)
    if all(k in kp_dict for k in ['left_elbow', 'left_shoulder', 'left_hip']):
        angles['left_shoulder'] = compute_joint_angle(
            kp_dict['left_shoulder'],
            kp_dict['left_elbow'],
            kp_dict['left_hip']
        )
    
    # Right shoulder angle (elbow -> shoulder <- hip)
    if all(k in kp_dict for k in ['right_elbow', 'right_shoulder', 'right_hip']):
        angles['right_shoulder'] = compute_joint_angle(
            kp_dict['right_shoulder'],
            kp_dict['right_elbow'],
            kp_dict['right_hip']
        )
    
    # Left hip angle (shoulder -> hip <- knee)
    if all(k in kp_dict for k in ['left_shoulder', 'left_hip', 'left_knee']):
        angles['left_hip'] = compute_joint_angle(
            kp_dict['left_hip'],
            kp_dict['left_shoulder'],
            kp_dict['left_knee']
        )
    
    # Right hip angle (shoulder -> hip <- knee)
    if all(k in kp_dict for k in ['right_shoulder', 'right_hip', 'right_knee']):
        angles['right_hip'] = compute_joint_angle(
            kp_dict['right_hip'],
            kp_dict['right_shoulder'],
            kp_dict['right_knee']
        )
    
    # Left knee angle (hip -> knee <- ankle)
    if all(k in kp_dict for k in ['left_hip', 'left_knee', 'left_ankle']):
        angles['left_knee'] = compute_joint_angle(
            kp_dict['left_knee'],
            kp_dict['left_hip'],
            kp_dict['left_ankle']
        )
    
    # Right knee angle (hip -> knee <- ankle)
    if all(k in kp_dict for k in ['right_hip', 'right_knee', 'right_ankle']):
        angles['right_knee'] = compute_joint_angle(
            kp_dict['right_knee'],
            kp_dict['right_hip'],
            kp_dict['right_ankle']
        )
    
    return angles
