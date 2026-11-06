import numpy as np

from brain_tumor.preprocessing import normalize_mri


def _head(height, width, offset=(0, 0), brightness=0.6):
    image = np.zeros((height, width, 3), dtype=np.float32)
    r, c = offset
    image[40 + r : 140 + r, 60 + c : 120 + c] = brightness
    image[80 + r : 90 + r, 80 + c : 90 + c] = brightness + 0.3
    return image


def test_output_is_square_rgb_in_unit_range():
    out = normalize_mri(_head(200, 300))
    assert out.shape[0] == out.shape[1] == 100 and out.shape[2] == 3
    assert out.min() >= 0 and out.max() <= 1


def test_framing_and_contrast_no_longer_change_the_result():
    reference = normalize_mri(_head(200, 300))
    shifted_darker = normalize_mri(_head(400, 260, offset=(150, 20), brightness=0.3))
    np.testing.assert_allclose(reference, shifted_darker, atol=1e-5)


def test_blank_image_does_not_crash():
    out = normalize_mri(np.zeros((64, 64, 3), dtype=np.float32))
    assert out.shape == (64, 64, 3) and not out.any()
