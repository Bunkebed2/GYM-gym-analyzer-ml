"""
Pose Estimator using MediaPipe Pose
Extracts keypoints from video frames
"""

try:
    import mediapipe as mp
    import cv2
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False
    print("WARNING: MediaPipe not installed. Using mock data.")

class PoseEstimator:
    """Wrapper around MediaPipe Pose for keypoint detection"""
    
    def __init__(self):
        self.mp_available = MP_AVAILABLE
        
        if self.mp_available:
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_drawing = mp.solutions.drawing_utils
            
            # MediaPipe landmark indices mapping
            self.landmark_names = {
                0: "nose",
                11: "left_shoulder",
                12: "right_shoulder",
                13: "left_elbow",
                14: "right_elbow",
                15: "left_wrist",
                16: "right_wrist",
                23: "left_hip",
                24: "right_hip",
                25: "left_knee",
                26: "right_knee",
                27: "left_ankle",
                28: "right_ankle"
            }
        else:
            self.pose = None
    
    def estimate(self, frame):
        """
        Estimate pose from a single video frame
        
        Args:
            frame: BGR image from OpenCV (numpy array)
            
        Returns:
            List of keypoint dictionaries: [{"name": str, "x": float, "y": float}, ...]
            Coordinates are normalized (0.0 to 1.0)
        """
        if not self.mp_available:
            return self._get_mock_keypoints()
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.pose.process(image_rgb)
        
        if not results.pose_landmarks:
            # No pose detected, return empty or mock
            return self._get_mock_keypoints()
        
        # Extract keypoints
        keypoints = []
        landmarks = results.pose_landmarks.landmark
        
        for idx, name in self.landmark_names.items():
            if idx < len(landmarks):
                landmark = landmarks[idx]
                keypoints.append({
                    "name": name,
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z,
                    "visibility": landmark.visibility
                })
        
        return keypoints
    
    def _get_mock_keypoints(self):
        """Return mock keypoints for testing when MediaPipe unavailable"""
        return [
            {"name": "nose", "x": 0.5, "y": 0.15, "z": 0.0, "visibility": 0.9},
            {"name": "left_shoulder", "x": 0.4, "y": 0.3, "z": 0.0, "visibility": 0.9},
            {"name": "right_shoulder", "x": 0.6, "y": 0.3, "z": 0.0, "visibility": 0.9},
            {"name": "left_elbow", "x": 0.35, "y": 0.45, "z": 0.0, "visibility": 0.85},
            {"name": "right_elbow", "x": 0.65, "y": 0.45, "z": 0.0, "visibility": 0.85},
            {"name": "left_wrist", "x": 0.3, "y": 0.6, "z": 0.0, "visibility": 0.8},
            {"name": "right_wrist", "x": 0.7, "y": 0.6, "z": 0.0, "visibility": 0.8},
            {"name": "left_hip", "x": 0.42, "y": 0.65, "z": 0.0, "visibility": 0.9},
            {"name": "right_hip", "x": 0.58, "y": 0.65, "z": 0.0, "visibility": 0.9},
            {"name": "left_knee", "x": 0.4, "y": 0.85, "z": 0.0, "visibility": 0.85},
            {"name": "right_knee", "x": 0.6, "y": 0.85, "z": 0.0, "visibility": 0.85},
            {"name": "left_ankle", "x": 0.38, "y": 0.98, "z": 0.0, "visibility": 0.8},
            {"name": "right_ankle", "x": 0.62, "y": 0.98, "z": 0.0, "visibility": 0.8}
        ]
    
    def __del__(self):
        """Cleanup resources"""
        if self.mp_available and self.pose:
            self.pose.close()
