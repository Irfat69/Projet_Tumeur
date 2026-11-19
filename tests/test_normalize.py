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


def test_gradcam_heatmap_is_placed_back_on_the_original_crop():
    from brain_tumor.inference import heatmap_on_original
    from brain_tumor.preprocessing import normalize_mri_with_box

    image = _head(200, 300)  # head occupies rows 40-140, cols 60-120
    _, box = normalize_mri_with_box(image)
    full = heatmap_on_original(np.ones((7, 7), dtype=np.float32), (300, 200), box)
    assert full.shape == (200, 300)
    assert full[40:140, 60:120].min() > 0.99
    assert full[:40].max() == 0 and full[:, 120:].max() == 0


def test_heatmap_without_box_covers_the_whole_image():
    from brain_tumor.inference import heatmap_on_original

    full = heatmap_on_original(np.ones((7, 7), dtype=np.float32), (30, 20))
    assert full.shape == (20, 30) and full.min() > 0.99
