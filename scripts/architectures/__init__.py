from .cnn_basic import build_model as build_cnn_basic
from .cnn_residual import build_model as build_cnn_residual
from .cnn_separable import build_model as build_cnn_separable
from .cnn_vgg import build_model as build_cnn_vgg
from .mlp_basic import build_model as build_mlp_basic
from .mlp_regularized import build_model as build_mlp_regularized
from .mlp_wide import build_model as build_mlp_wide


MODEL_BUILDERS = {
    "cnn_basic": build_cnn_basic,
    "cnn_vgg": build_cnn_vgg,
    "cnn_residual": build_cnn_residual,
    "cnn_separable": build_cnn_separable,
    "mlp_basic": build_mlp_basic,
    "mlp_wide": build_mlp_wide,
    "mlp_regularized": build_mlp_regularized,
}
MODEL_GROUPS = {name: (name,) for name in MODEL_BUILDERS}
MODEL_GROUPS.update({
    "cnn_all": tuple(name for name in MODEL_BUILDERS if name.startswith("cnn_")),
    "mlp_all": tuple(name for name in MODEL_BUILDERS if name.startswith("mlp_")),
    "all": tuple(MODEL_BUILDERS),
})


def build_model(name, class_count):
    return MODEL_BUILDERS[name](class_count)
