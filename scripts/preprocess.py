from pathlib import Path

import cv2
import numpy as np
import tqdm

DATA_IN = Path("data/dl_challenge")
DATA_OUT = Path("data/split")
P_TRAIN = 0.8

# TODO: Replace those with 90/99th percentiles
DEPTH_MIN = 0.5
DEPTH_MAX = 1.5


def load_raw_data(folder):
    bbox3d = np.load(folder / "bbox3d.npy")
    mask = np.load(folder / "mask.npy")
    points = np.load(folder / "pc.npy")
    rgb = cv2.imread(str(folder / "rgb.jpg"))

    data = {
        "bbox3d": bbox3d,
        "mask": mask,
        "points": points,
        "rgb": rgb,
    }
    return data


def extract_intrinsics(points, image):
    height, width = image.shape[:2]

    # Sample points on a grid over the image, ignoring the image border
    grid_size = 10
    x = np.linspace(width / 10, (width * 9 / 10), grid_size, dtype=int)
    y = np.linspace(height / 10, (height * 9 / 10), grid_size, dtype=int)
    xx, yy = np.meshgrid(x, y)
    image_points = np.vstack([xx.ravel(), yy.ravel()]).T.astype(np.float32)
    object_points = points[:, yy, xx]
    object_points = object_points.transpose(1, 2, 0).reshape(-1, 3).astype(np.float32)

    valid_mask = object_points[:, 2] > DEPTH_MIN
    valid_mask &= object_points[:, 2] < DEPTH_MAX
    # print(f"{valid_mask.sum()}/{len(valid_mask)} valid points")

    object_points = object_points[valid_mask]
    image_points = image_points[valid_mask]

    # Basic initial guess using image dimensions
    camera_matrix_init = np.array(
        [[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], dtype=np.float32
    )

    # Calibrate camera using the correspondences
    _, camera_matrix, _, _, _ = cv2.calibrateCamera(
        [object_points.reshape(-1, 1, 3)],
        [image_points.reshape(-1, 1, 2)],
        (width, height),
        camera_matrix_init,
        None,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
    )

    return camera_matrix


def merge_rgbd(points, rgb):
    """Merge point cloud and rgb image to a single RGBD image."""
    depth = points.transpose(1, 2, 0)[:, :, 2:]  # CHW -> HWC
    # TODO: Properly normalize depth
    depth = (depth - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN)
    depth = (depth * 255).astype(np.uint8)
    rgbd = np.concatenate([rgb, depth], axis=2)
    return rgbd


def bboxes_to_xyzwlhyaw(bboxes):
    """Convert 8 corners of a 3D bounding box to (x, y, z, w, l, h, yaw)"""
    result = []

    for bbox in bboxes:
        # Compute the center
        x = bbox[:, 0].mean()
        y = bbox[:, 1].mean()
        z = bbox[:, 2].mean()

        # Compute width, length, height
        w = np.linalg.norm(bbox[0] - bbox[1])
        l = np.linalg.norm(bbox[1] - bbox[2])
        h = np.linalg.norm(bbox[0] - bbox[4])

        # Compute yaw angle
        yaw = np.arctan2(bbox[1][1] - bbox[0][1], bbox[1][0] - bbox[0][0])

        result.append(np.array([x, y, z, w, l, h, yaw]))

    return np.array(result)


def process_folder(folder):
    data = load_raw_data(folder)

    return {
        "K": extract_intrinsics(data["points"], data["rgb"]),
        "rgbd": merge_rgbd(data["points"], data["rgb"]),
        "bbox": None,  # TODO: Create from mask (simple min/max)
        "bbox3d": bboxes_to_xyzwlhyaw(data["bbox3d"]),
    }


def save_data(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    # TODO: Save in COCO format

    np.save(folder / "bbox3d.npy", data["bbox3d"])
    np.save(folder / "K.npy", data["K"])  # Might be useful for vis later on
    cv2.imwritemulti(folder / "rgbd.tiff", data["rgbd"].transpose(2, 0, 1))


if __name__ == "__main__":
    raw_folders = list(Path(DATA_IN).iterdir())
    count = len(raw_folders)
    print(f"Found a total of {count} samples.")

    np.random.seed(25565)
    train_ids = np.random.choice(count, size=int(P_TRAIN * count), replace=False)
    val_ids = [i for i in range(count) if i not in train_ids]

    splits = {
        "train": train_ids,
        "val": val_ids,
    }

    for split, split_ids in splits.items():
        for idx in tqdm.tqdm(split_ids, desc=f"Processing {split} data"):
            folder = raw_folders[idx]
            data = process_folder(folder)
            save_data(DATA_OUT / split / f"{idx:04d}", data)
