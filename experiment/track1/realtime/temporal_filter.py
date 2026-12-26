from gesture_pipeline import GESTURES


class TemporalFilter:

    def __init__(self, confirm_frames=3):

        if confirm_frames < 1:
            raise ValueError(
                "confirm_frames must be >= 1"
            )

        self.confirm_frames = confirm_frames

        self.reset()

    # ======================================
    # Reset
    # ======================================

    def reset(self):

        self.candidate = "None"
        self.count = 0
        self.stable_gesture = "None"

    # ======================================
    # Update gesture
    # ======================================

    def update(self, gesture):

        # No hand detected
        if gesture == "NO_HAND":

            self.reset()

            return "NO_HAND"

        # Unknown gesture
        if gesture not in GESTURES:

            self.reset()

            return "None"

        # Same gesture
        if gesture == self.candidate:

            self.count = min(
                self.count + 1,
                self.confirm_frames,
            )

        # New gesture
        else:

            self.candidate = gesture
            self.count = 1
            self.stable_gesture = "None"

        # Confirm gesture
        if self.count >= self.confirm_frames:

            self.stable_gesture = gesture

        return self.stable_gesture