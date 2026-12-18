from __future__ import annotations

import numpy as np
from PIL import Image
import pytest
import tifffile

from imaging import ImageLoadError, load_image, to_display_uint8, window_to_uint8


def test_load_raw16_tiff_preserves_pixels(tmp_path) -> None:
    source = np.array(
        [[0, 1, 255], [256, 32768, 65535]],
        dtype=np.uint16,
    )
    path = tmp_path / "raw16.tiff"
    tifffile.imwrite(path, source, photometric="minisblack")

    frame = load_image(path)

    assert frame.width == 3
    assert frame.height == 2
    assert frame.bit_depth == 16
    assert frame.channels == 1
    assert frame.page_count == 1
    assert frame.image.dtype == np.uint16
    assert np.array_equal(frame.image, source)
    assert frame.minimum == 0
    assert frame.maximum == 65535


def test_display_conversion_does_not_modify_raw16() -> None:
    source = np.array([[0, 1000], [40000, 65535]], dtype=np.uint16)
    original = source.copy()

    display = to_display_uint8(source, lower_percentile=0, upper_percentile=100)

    assert display.dtype == np.uint8
    assert display.shape == source.shape
    assert np.array_equal(source, original)
    assert not np.shares_memory(display, source)


def test_display_window_does_not_modify_raw16() -> None:
    source = np.array([[0, 1000], [40000, 65535]], dtype=np.uint16)
    original = source.copy()

    display = window_to_uint8(source, 1000, 40000)

    assert display.tolist() == [[0, 0], [255, 255]]
    assert np.array_equal(source, original)
    assert not np.shares_memory(display, source)


def test_load_rgb_jpeg(tmp_path) -> None:
    source = np.zeros((8, 10, 3), dtype=np.uint8)
    source[:, :, 0] = 200
    path = tmp_path / "sample.jpg"
    Image.fromarray(source, mode="RGB").save(path)

    frame = load_image(path)

    assert frame.width == 10
    assert frame.height == 8
    assert frame.bit_depth == 8
    assert frame.channels == 3
    assert frame.image.dtype == np.uint8


def test_load_rgb_png(tmp_path) -> None:
    source = np.zeros((7, 9, 3), dtype=np.uint8)
    source[:, :, 1] = 173
    path = tmp_path / "sample.png"
    Image.fromarray(source, mode="RGB").save(path)

    frame = load_image(path)

    assert (frame.width, frame.height) == (9, 7)
    assert frame.bit_depth == 8
    assert frame.channels == 3
    assert np.array_equal(frame.image, source)
    assert frame.metadata["format"] == "PNG"


def test_load_rgba_png_discards_alpha_channel(tmp_path) -> None:
    source = np.zeros((6, 8, 4), dtype=np.uint8)
    source[:, :, :3] = (10, 20, 30)
    source[:, :, 3] = 100
    path = tmp_path / "alpha.png"
    Image.fromarray(source, mode="RGBA").save(path)

    frame = load_image(path)

    assert frame.channels == 3
    assert frame.image.shape == (6, 8, 3)
    assert np.all(frame.image == (10, 20, 30))
    assert frame.metadata["original_mode"] == "RGBA"


def test_load_16bit_grayscale_png_preserves_pixels(tmp_path) -> None:
    source = np.array([[0, 256], [32768, 65535]], dtype=np.uint16)
    path = tmp_path / "gray16.png"
    Image.fromarray(source).save(path)

    frame = load_image(path)

    assert frame.bit_depth == 16
    assert frame.channels == 1
    assert frame.image.dtype == np.uint16
    assert np.array_equal(frame.image, source)


def test_load_first_page_and_report_page_count(tmp_path) -> None:
    pages = np.stack(
        [
            np.full((4, 5), 100, dtype=np.uint16),
            np.full((4, 5), 200, dtype=np.uint16),
        ]
    )
    path = tmp_path / "multipage.tiff"
    with tifffile.TiffWriter(path) as writer:
        for page in pages:
            writer.write(page, photometric="minisblack")

    frame = load_image(path)

    assert frame.page_count == 2
    assert np.array_equal(frame.image, pages[0])


def test_load_rgb_bmp(tmp_path) -> None:
    source = np.zeros((9, 11, 3), dtype=np.uint8)
    source[:, :, :] = (17, 101, 233)
    path = tmp_path / "sample.bmp"
    Image.fromarray(source, mode="RGB").save(path)

    frame = load_image(path)

    assert frame.bit_depth == 8
    assert frame.channels == 3
    assert frame.metadata["format"] == "BMP"
    assert np.array_equal(frame.image, source)


def test_load_lzw_compressed_16bit_tiff_without_imagecodecs(tmp_path) -> None:
    source = np.arange(15 * 17, dtype=np.uint16).reshape(15, 17) * 127
    path = tmp_path / "compressed_lzw.tiff"
    Image.fromarray(source).save(path, compression="tiff_lzw")

    frame = load_image(path)

    assert frame.bit_depth == 16
    assert frame.channels == 1
    assert frame.metadata["compression"] == "LZW"
    assert np.array_equal(frame.image, source)


def test_reject_unsupported_extension(tmp_path) -> None:
    path = tmp_path / "sample.webp"
    path.write_bytes(b"not an image")

    with pytest.raises(ImageLoadError, match="지원하지 않는 확장자"):
        load_image(path)


def test_reject_missing_file(tmp_path) -> None:
    with pytest.raises(ImageLoadError, match="찾을 수 없습니다"):
        load_image(tmp_path / "missing.tiff")
