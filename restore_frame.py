"""Восстановление центрального кадра видео с увеличением вдвое"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


def upscale(image):
    return cv.resize(image, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC).clip(0, 1)


def flow_between(first, second):
    return cv.calcOpticalFlowFarneback(first, second, None, 0.5, 3, 15, 4, 5, 1.2, 0)


def offsets(reference, frame, alignment):
    if alignment == "none":
        return 0.0, 0.0
    if alignment == "shift":
        h, w = reference.shape
        if min(h, w) < 2:
            return 0.0, 0.0
        window = cv.createHanningWindow((w, h), cv.CV_32F)
        first, second = reference.astype("float32"), frame.astype("float32")
        shift, score = cv.phaseCorrelate(first - first.mean(), second - second.mean(), window)
        return shift if score > 0 and np.isfinite(shift).all() else (0.0, 0.0)

    if alignment != "flow":
        raise ValueError(f"Неизвестный способ совмещения: {alignment}")
    flow = flow_between(reference, frame)
    flow = cv.resize(flow, None, fx=2, fy=2, interpolation=cv.INTER_LINEAR)
    return flow[..., 0], flow[..., 1]


def warp_to_output(frames, reference_index=None, alignment="flow", shifts=None):
    center = len(frames) // 2 if reference_index is None else reference_index
    h, w = frames[center].shape
    yy, xx = np.indices((2 * h, 2 * w), dtype="float32")
    xx, yy = (xx + 0.5) / 2 - 0.5, (yy + 0.5) / 2 - 0.5
    output = np.empty((len(frames), 2 * h, 2 * w), dtype="float32")

    for i, frame in enumerate(frames):
        gray = frame.astype("float32") / 255
        if i == center:
            output[i] = upscale(gray)
            continue

        dx, dy = offsets(frames[center], frame, alignment) if shifts is None else shifts[i]
        warped = cv.remap(gray, xx + dx, yy + dy, cv.INTER_CUBIC,
                          borderMode=cv.BORDER_REFLECT_101)
        output[i] = warped.clip(0, 1)
    return output


def sharpness_weights(images):
    h, w = images.shape[1:]
    detail = []
    for image in images:
        middle = image[h // 4:h - h // 4, w // 6:w - w // 6]
        smooth = cv.GaussianBlur(middle, (3, 3), 0.8)
        detail.append(cv.Laplacian(smooth, cv.CV_32F).var())

    detail = np.asarray(detail, dtype="float32")
    return np.clip(detail / (np.median(detail) + 1e-8), 0.5, 2)


def fuse_output(images, weighted=True):
    if not weighted:
        return images.mean(axis=0)

    median = np.median(images, axis=0)
    total = np.zeros_like(median)
    result = np.zeros_like(median)
    for image, sharpness in zip(images, sharpness_weights(images)):
        weight = sharpness / (1 + ((image - median) / 0.10)**2)
        result += weight * image
        total += weight

    return result / total


def blend_axis(start, end, size, overlap):
    weight = np.ones(end - start, dtype="float32")
    ramp = np.minimum(1, (np.arange(end - start, dtype="float32") + 1) / overlap)
    if start > 0:
        weight *= ramp
    if end < size:
        weight *= ramp[::-1]
    return weight


def fuse_frames(frames, reference_index, weighted=True, alignment="flow"):
    h, w = frames.shape[1:]
    if max(h, w) <= 256:
        return fuse_output(warp_to_output(frames, reference_index, alignment), weighted)

    # один общий сдвиг оцениваем на всей области, в том числе при обработке частями
    shifts = None
    if alignment == "shift":
        shifts = [offsets(frames[reference_index], frame, "shift") for frame in frames]

    # перекрытие сглаживает стыки, а размер участка ограничивает расход памяти
    result = np.zeros((2 * h, 2 * w), dtype="float32")
    total = np.zeros_like(result)
    for y in range(0, h, 224):
        top, bottom = max(0, y - 32), min(h, y + 256)
        wy = blend_axis(2 * top, 2 * bottom, 2 * h, 128)
        for x in range(0, w, 224):
            left, right = max(0, x - 32), min(w, x + 256)
            wx = blend_axis(2 * left, 2 * right, 2 * w, 128)
            tile = frames[:, top:bottom, left:right]
            warped = warp_to_output(tile, reference_index, alignment, shifts)
            restored = fuse_output(warped, weighted)
            area = np.s_[2 * top:2 * bottom, 2 * left:2 * right]
            result[area] += restored * wy[:, None] * wx
            total[area] += wy[:, None] * wx
    return result / total


def crop_image(image, roi):
    if roi is None:
        return image
    x, y, w, h = roi
    height, width = image.shape[:2]
    if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
        raise ValueError(f"Область {roi} выходит за границы кадра {width} x {height}")
    return image[y:y + h, x:x + w]


def open_at(path, start):
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Видео не открывается: {path}")
    if start == 0 or cap.set(cv.CAP_PROP_POS_FRAMES, start):
        return cap

    cap.release()
    cap = cv.VideoCapture(str(path))
    for _ in range(start):
        if not cap.grab():
            cap.release()
            raise ValueError(f"В видео нет кадра {start}")
    return cap


def read_series(path, center, radius, roi=None):
    if center < 0:
        raise ValueError("Номер кадра должен быть от нуля")
    start = max(0, center - radius)
    cap = open_at(path, start)
    gray, reference = [], None
    try:
        for index in range(start, center + radius + 1):
            ok, frame = cap.read()
            if not ok:
                break
            crop = crop_image(frame, roi)
            gray.append(cv.cvtColor(crop, cv.COLOR_BGR2GRAY))
            if index == center:
                reference = crop.copy()
    finally:
        cap.release()

    if reference is None:
        raise ValueError(f"В видео нет доступного кадра {center}")
    return np.stack(gray), center - start, reference


def render_image(reference, brightness, grayscale=False):
    y = np.rint(brightness.clip(0, 1) * 255).astype("uint8")
    if grayscale:
        return y

    center = cv.cvtColor(reference, cv.COLOR_BGR2YCrCb)
    color = cv.resize(center, (y.shape[1], y.shape[0]), interpolation=cv.INTER_CUBIC)
    color[..., 0] = y
    return cv.cvtColor(color, cv.COLOR_YCrCb2BGR)


def restore_video_frame(video, frame, roi=None, mode="fusion", grayscale=False,
                        alignment="flow", weighted=True):
    radius = {"fusion": 15, "fast": 8, "single": 0}
    if mode not in radius:
        raise ValueError("Допустимые режимы: fusion, fast и single")
    gray, center, reference = read_series(video, frame, radius[mode], roi)
    if mode == "fast" and len(gray) > 5:
        indices = center + np.arange(-8, 9, 4)
        indices = indices[(indices >= 0) & (indices < len(gray))]
        gray = gray[indices]
        center = int(np.count_nonzero(indices < center))

    if mode == "single" or len(gray) == 1:
        brightness = upscale(gray[center].astype("float32") / 255)
    else:
        brightness = fuse_frames(gray, center, weighted, alignment)
    return render_image(reference, brightness, grayscale)


def save_png(image, path):
    ok, encoded = cv.imencode(".png", image)
    if not ok:
        raise OSError("Не удалось закодировать PNG")
    Path(path).write_bytes(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="входной ролик")
    parser.add_argument("output", type=Path, help="куда записать PNG")
    parser.add_argument("--frame", required=True, type=int, help="номер центрального кадра, начиная с нуля")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="область в исходных пикселях")
    parser.add_argument("--mode", choices=["fusion", "fast", "single"], default="fusion",
                        help="до 31 кадра, до пяти кадров с шагом четыре или один кадр")
    parser.add_argument("--gray", action="store_true", help="сохранить только яркость")
    parser.add_argument("--alignment", choices=["none", "shift", "flow"], default="flow",
                        help="без сдвига, один сдвиг или плотный оптический поток")
    parser.add_argument("--mean", action="store_true", help="дать всем кадрам одинаковый вес")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.video.resolve() == args.output.resolve():
        parser.error("Укажите отдельный выходной файл с расширением .png")

    cv.setNumThreads(1)
    try:
        result = restore_video_frame(args.video, args.frame, args.roi, args.mode, args.gray,
                                     args.alignment, not args.mean)
        save_png(result, args.output)
    except (ValueError, OSError, cv.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.output} ({result.shape[1]} x {result.shape[0]})")


if __name__ == "__main__":
    main()

