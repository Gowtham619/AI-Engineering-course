import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from conv_nets import (VERTICAL_EDGE, FlatMLP, SmallCNN, accuracy, augment_with_shifts,  # noqa: E402
                       conv2d, count_parameters, load_digit_images, max_pool2d, output_size,
                       shift_left, shift_right, train_classifier)


def test_output_size_formula():
    assert output_size(8, kernel=3, padding=1) == 8            # "same" padding keeps the size
    assert output_size(32, kernel=5) == 28
    assert output_size(224, kernel=7, stride=2, padding=3) == 112
    assert output_size(28, kernel=2, stride=2) == 14           # a 2 x 2 pool halves it


def test_convolution_worked_example():
    image = torch.tensor([[[[1.0, 2.0, 3.0],
                            [4.0, 5.0, 6.0],
                            [7.0, 8.0, 9.0]]]])
    kernel = torch.tensor([[[[1.0, 0.0],
                             [0.0, -1.0]]]])                    # top-left minus bottom-right
    assert conv2d(image, kernel)[0, 0].tolist() == [[-4.0, -4.0], [-4.0, -4.0]]


def test_edge_filter_fires_only_at_the_edge():
    image = torch.zeros(1, 1, 5, 6)
    image[..., 3:] = 1.0
    response = conv2d(image, VERTICAL_EDGE)
    assert response.shape == (1, 1, 3, 4)
    assert response[0, 0, 0].tolist() == [0.0, 3.0, 3.0, 0.0]


@pytest.mark.parametrize("stride, padding", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_conv2d_matches_pytorch(stride, padding):
    torch.manual_seed(0)
    x, weight, bias = torch.randn(3, 4, 9, 7), torch.randn(5, 4, 3, 3), torch.randn(5)
    ours = conv2d(x, weight, bias, stride, padding)
    theirs = nn.functional.conv2d(x, weight, bias, stride=stride, padding=padding)
    assert ours.shape == theirs.shape and torch.allclose(ours, theirs, atol=1e-5)
    assert ours.shape[-2] == output_size(9, 3, stride, padding)


def test_max_pool_matches_pytorch():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, 6)
    assert torch.equal(max_pool2d(x, 2), nn.functional.max_pool2d(x, 2))
    small = torch.tensor([[[[1.0, 5.0], [3.0, 2.0]]]])
    assert max_pool2d(small, 2).item() == 5.0


def test_convolution_is_translation_equivariant():
    # Shift the input, and the output shifts by the same amount (away from the borders).
    torch.manual_seed(0)
    x, weight = torch.randn(2, 1, 8, 8), torch.randn(4, 1, 3, 3)
    shifted_then_convolved = conv2d(shift_right(x), weight, padding=1)
    convolved_then_shifted = shift_right(conv2d(x, weight, padding=1))
    assert torch.allclose(shifted_then_convolved[..., 2:-1], convolved_then_shifted[..., 2:-1], atol=1e-6)


def test_a_convolution_layer_has_few_parameters_however_large_the_image():
    layer = nn.Conv2d(3, 16, kernel_size=3)
    assert count_parameters(layer) == 16 * 3 * 3 * 3 + 16 == 448          # independent of image size
    dense = nn.Linear(3 * 224 * 224, 16)
    assert count_parameters(dense) > 5000 * count_parameters(layer)


def test_cnn_shapes_and_parameters():
    model = SmallCNN()
    assert model(torch.zeros(5, 1, 8, 8)).shape == (5, 10)
    assert count_parameters(model) == (16 * 9 + 16) + (32 * 16 * 9 + 32) + (512 * 10 + 10) == 9930
    assert count_parameters(SmallCNN(global_pool=True)) == 160 + 4640 + (32 * 10 + 10)
    assert model.features(torch.zeros(1, 1, 8, 8)).shape == (1, 32, 8, 8)


@pytest.fixture(scope="module")
def digits():
    return load_digit_images()


def test_shift_helpers(digits):
    x = digits[0][:4]
    assert torch.equal(shift_left(shift_right(x))[..., :-1], x[..., :-1])   # round trip, except the lost column
    augmented_x, augmented_y = augment_with_shifts(x, digits[1][:4])
    assert augmented_x.shape == (12, 1, 8, 8) and augmented_y.shape == (12,)


def test_cnn_learns_digits_but_is_not_shift_invariant_by_itself(digits):
    x_train, y_train, x_test, y_test = digits
    torch.manual_seed(0)
    model = SmallCNN()
    train_classifier(model, x_train, y_train, epochs=6)
    assert accuracy(model, x_test, y_test) > 0.95
    assert accuracy(model, shift_right(x_test), y_test) < 0.8        # one pixel is enough to hurt badly


def test_training_on_shifted_copies_fixes_it_and_the_cnn_gains_most(digits):
    x_train, y_train, x_test, y_test = digits
    shifted = shift_right(x_test)
    scores = {}
    for name, make in (("mlp", FlatMLP), ("cnn", SmallCNN)):
        torch.manual_seed(0)
        model = make()
        train_classifier(model, *augment_with_shifts(x_train, y_train), epochs=4)
        scores[name] = (accuracy(model, x_test, y_test), accuracy(model, shifted, y_test))
    assert scores["cnn"][1] > 0.93                                   # shifted images are now handled
    assert scores["cnn"][0] > scores["mlp"][0] and scores["cnn"][1] > scores["mlp"][1]
