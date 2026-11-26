import numpy as np

def scale_center(
        original_width,
        original_height,
        center_x,
        center_y,
        target_width = 512,
        target_height = 288
):
    """
    Scale the center coordinates from the original image size to the target image size.

    Parameters:
    - original_width: Width of the original image.
    - original_height: Height of the original image.
    - center_x: X coordinate of the center in the original image.
    - center_y: Y coordinate of the center in the original image.
    - target_width: Width of the target image (default is 512).
    - target_height: Height of the target image (default is 288).

    Returns:
    - A tuple (scaled_center_x, scaled_center_y) representing the scaled center coordinates.
    """
    scaled_x = center_x * target_width / original_width
    scaled_y = center_y * target_height / original_height

    return scaled_x, scaled_y

def create_heatmap(
        width,
        height,
        center_x,
        center_y,
        radius = 2.5
):
    """
    Create a binary disk heatmap centered at (center_x, center_y).

    Parameters:
    - width: Width of the heatmap.
    - height: Height of the heatmap.
    - center_x: X coordinate of the center in the heatmap.
    - center_y: Y coordinate of the center in the heatmap.
    - radius: Disk radius in target-image pixels (default is 2.5).

    Returns:
    - A 2D numpy array representing the heatmap.
    """
    heatmap = np.zeros((height, width), dtype=np.float32)
    
    yy, xx = np.ogrid[:height, :width]

    mask = (
        (xx - center_x) ** 2 +
        (yy - center_y) ** 2
    ) <= radius ** 2

    heatmap[mask] = 1.0

    return heatmap

def build_heatmap_from_original(
        original_width,
        original_height,
        center_x,
        center_y,
        target_width=512,
        target_height=288,
        radius=2.5
):
    if center_x is None or center_y is None:
        heatmap = np.zeros((target_height, target_width), dtype=np.float32)
        return heatmap

    scaled_x, scaled_y = scale_center(
        original_width=original_width,
        original_height=original_height,
        center_x=center_x,
        center_y=center_y,
        target_width=target_width,
        target_height=target_height
    )

    heatmap = create_heatmap(
        width=target_width,
        height=target_height,
        center_x=scaled_x,
        center_y=scaled_y,
        radius=radius
    )

    return heatmap

def get_frame_action(status):
    if status == "visible":
        return 'positive'
    elif status == "blurred_visible":
        return 'positive'
    elif status == "fully_occluded":
        return 'empty'
    elif status == "out_of_frame":
        return 'empty'
    elif status == "uncertain":
        return 'skip'

    raise ValueError(f"Unknown frame status: {status}")

def build_heatmap_for_frame(
        frame,
        target_width=512,
        target_height=288,
        radius=2.5
):
    action = get_frame_action(frame['status'])

    if action == 'positive':
        heatmap = build_heatmap_from_original(
            original_width=frame['width'],
            original_height=frame['height'],
            center_x=frame['center_x'],
            center_y=frame['center_y'],
            target_width=target_width,
            target_height=target_height,
            radius=radius
        )
    elif action == 'empty':
        heatmap = np.zeros((target_height, target_width), dtype=np.float32)
    elif action == 'skip':
        return None

    return heatmap

def is_valid_sequence(sequence):
    if len(sequence) != 3:
        return False

    if sequence[1]["frame_id"] != sequence[0]["frame_id"] + 1:
        return False

    if sequence[2]["frame_id"] != sequence[1]["frame_id"] + 1:
        return False
    for frame in sequence:
        action = get_frame_action(frame["status"])

        if action == "skip":
            return False
    return True

if __name__ == "__main__":
    print(get_frame_action("visible"))           # positive
    print(get_frame_action("blurred_visible"))   # positive
    print(get_frame_action("fully_occluded"))    # empty
    print(get_frame_action("out_of_frame"))      # empty
    print(get_frame_action("uncertain"))          # skip

