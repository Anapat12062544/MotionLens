import numpy as np
import pytest

from motionlens.geometry import fit_homography, ground_contact, project

# A plausible broadcast-style view of a 120 x 53.33 yd field (image -> world).
H_TRUE = np.linalg.inv(
    np.array([[9.0, -4.0, 300.0], [0.5, -6.0, 700.0], [0.0, -0.004, 1.0]])
)


def _landmarks():
    world = np.array(
        [[x, y] for x in (10, 30, 50, 70, 90, 110) for y in (0, 23.58, 53.33)], dtype=float
    )
    image = project(np.linalg.inv(H_TRUE), world)
    return image, world


def test_ground_contact_is_bottom_centre():
    assert ground_contact(np.array([[10, 20, 30, 100]])).tolist() == [[20.0, 100.0]]


def test_project_round_trip():
    image, world = _landmarks()
    assert np.allclose(project(H_TRUE, image), world, atol=1e-6)
    assert np.allclose(project(np.linalg.inv(H_TRUE), project(H_TRUE, image)), image, atol=1e-6)


def test_fit_recovers_known_homography_and_field_dimensions():
    image, world = _landmarks()
    H, rmse, inliers = fit_homography(image, world)
    assert rmse < 1e-4 and inliers.all()
    # An unseen point: the far corner of the field must land at (120, 53.33).
    corner = project(np.linalg.inv(H_TRUE), [[120.0, 53.33]])
    assert np.allclose(project(H, corner), [[120.0, 53.33]], atol=1e-4)


def test_ransac_rejects_a_bad_landmark():
    image, world = _landmarks()
    image[3] += [80.0, -60.0]  # one mis-clicked landmark
    _, rmse, inliers = fit_homography(image, world, ransac_threshold=0.5)
    assert not inliers[3] and inliers.sum() == len(world) - 1
    assert rmse < 1e-3


def test_four_points_is_an_exact_fit():
    image, world = _landmarks()
    idx = [0, 2, 15, 17]  # four corners, no three collinear
    H, _, _ = fit_homography(image[idx], world[idx])
    assert np.allclose(project(H, image), world, atol=1e-4)


@pytest.mark.parametrize("n", [0, 3])
def test_too_few_points_raises(n):
    image, world = _landmarks()
    with pytest.raises(ValueError, match="at least 4"):
        fit_homography(image[:n], world[:n])


def test_collinear_landmarks_raise():
    pts = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
    with pytest.raises(ValueError, match="failed"):
        fit_homography(pts, pts)
