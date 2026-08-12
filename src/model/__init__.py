from typing import Tuple, Optional, Union
from dataclasses import dataclass
from omegaconf import OmegaConf
import math

from .goat2d_fx import GOAT2D_FX
from .goat2d_vx import GOAT2D_VX
from .goat2d_fx_ablation import GOAT2D_FX_Ablation
from .goat2d_fx_ae import GOAT2D_FX_AE
from .goat2d_vx_ae import GOAT2D_VX_AE

SUPPORTED_MODELS = {
    "goat2d_fx": GOAT2D_FX,
    "goat2d_vx": GOAT2D_VX,
    "goat2d_fx_ablation": GOAT2D_FX_Ablation,
    "goat2d_fx_ae": GOAT2D_FX_AE,
    "goat2d_vx_ae": GOAT2D_VX_AE,
}

def init_model(
        input_size: int,
        output_size: int,
        model: str = "goat2d_vx",
        config: Optional[dataclass] = None,
        use_encoder_decoder: bool = True
):
    """
    Initialize the model based on the provided model name and configuration.
    
    Args:
        input_size (int): The size of the input data.
        output_size (int): The size of the output data.
        model (str): The name of the model to initialize. Default is "goat2d_vx".
        config (Optional[dataclass]): Configuration object for the model. Default is None.
        use_encoder_decoder (bool): Whether to use encoder/decoder (only applies to ablation model). Default is True.
    
    Returns:
        An instance of the specified model.
    """
    supported_models = [
        "goat2d_vx",
        "goat2d_fx",
        "goat2d_fx_ablation",
        "goat2d_fx_ae",
        "goat2d_vx_ae",
    ]
    assert model.lower() in supported_models, (
        f"model {model} not supported, only support {supported_models} "
    )

    if model.lower() == "goat2d_vx":
        return GOAT2D_VX(
            input_size = input_size,
            output_size = output_size,
            config = config)
    elif model.lower() == "goat2d_fx":
        return GOAT2D_FX(
            input_size = input_size,
            output_size = output_size,
            config = config)
    elif model.lower() == "goat2d_fx_ablation":
        return GOAT2D_FX_Ablation(
            input_size = input_size,
            output_size = output_size,
            config = config,
            use_encoder_decoder = use_encoder_decoder)
    elif model.lower() == "goat2d_fx_ae":
        return GOAT2D_FX_AE(
            input_size = input_size,
            output_size = output_size,
            config = config)
    elif model.lower() == "goat2d_vx_ae":
        return GOAT2D_VX_AE(
            input_size = input_size,
            output_size = output_size,
            config = config)
    else:
        raise NotImplementedError(f"Model {model} is not implemented.")