from __future__ import annotations

import glob
import json
import os
import pickle
import random
import sys
from typing import TYPE_CHECKING, Any, Literal, Sequence, Union

import varname
from objprint import objstr
from rich.console import Console

if TYPE_CHECKING:
    import numpy as np
    import torch
    from PIL import Image


def _lo_print(xs: tuple[Any, ...], names: list[str], verbose: int) -> None:
    console = Console()
    np_mod = sys.modules.get("numpy")
    torch_mod = sys.modules.get("torch")

    for x, name in zip(xs, names):
        if np_mod is not None and isinstance(x, np_mod.ndarray):
            text = f"[orange1]Array {name}[/orange1] {x.shape} {x.dtype}"
            if x.size > 0:
                text += f" ∈ [{x.min()}, {x.max()}]"
            if verbose >= 1:
                text += f" μ = {x.mean()} σ = {x.std()}"
            if np_mod.isnan(x).any():
                text += "[red] NaN![/red]"
            if np_mod.isinf(x).any():
                text += "[red] Inf![/red]"
            console.print(text)

            if x.size < 50 or verbose >= 2:
                print(x)

        elif torch_mod is not None and torch_mod.is_tensor(x):
            text = f"[orange1]Tensor {name}[/orange1] {x.shape} {x.dtype} {x.device}"
            if x.numel() > 0:
                text += f" ∈ [{x.min().item()}, {x.max().item()}]"
            if verbose >= 1:
                text += f" μ = {x.mean().item()} σ = {x.std().item()}"
            if torch_mod.isnan(x).any():
                text += "[red] NaN![/red]"
            if torch_mod.isinf(x).any():
                text += "[red] Inf![/red]"
            console.print(text)

            if x.numel() < 50 or verbose >= 2:
                print(x)

        else:
            console.print(f"[orange1]{type(x)} {name}[/orange1] {objstr(x)}")


def lo(*xs: Any, verbose: int = 0) -> None:
    """Inspect array-like objects and report statistics.

    Args:
        xs (Any): array-like objects (or any Python objects) to inspect.
        verbose (int, optional): level of verbosity; set to 1 to report mean and std, 2 to print the content. Defaults to 0.
    """
    names = []
    for i in range(len(xs)):
        try:
            names.append(varname.argname(f"xs[{i}]", func=lo))
        except Exception:
            names.append("UNKNOWN")
    _lo_print(xs, names, verbose)


def log(*xs: Any, verbose: int = 0) -> None:
    """Alias of :func:`kiui.utils.lo`."""
    names = []
    for i in range(len(xs)):
        try:
            names.append(varname.argname(f"xs[{i}]", func=log))
        except Exception:
            names.append("UNKNOWN")
    _lo_print(xs, names, verbose)


def seed_everything(seed: int = 42, verbose: bool = False, strict: bool = False) -> None:
    """Set random seeds for Python ``random``, and for ``numpy`` / ``torch`` if imported.

    Args:
        seed (int, optional): random seed. Defaults to 42.
        verbose (bool, optional): whether to report each seed setting. Defaults to False.
        strict (bool, optional): whether to enable strict deterministic mode for PyTorch. Defaults to False.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    if verbose:
        print(f"[INFO] set random.seed = {seed}")

    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        np_mod.random.seed(seed)
        if verbose:
            print(f"[INFO] set np.random.seed = {seed}")
    elif verbose:
        print("[INFO] numpy not imported, skip setting seed")

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        if torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed(seed)
        if verbose:
            print(f"[INFO] set torch.manual_seed = {seed}")

        if strict:
            torch_mod.backends.cudnn.deterministic = True
            torch_mod.backends.cudnn.benchmark = False
            torch_mod.use_deterministic_algorithms(True)
            if verbose:
                print("[INFO] set strict deterministic mode for torch.")
    elif verbose:
        print("[INFO] torch not imported, skip setting seed")


def read_json(path: str) -> Any:
    """Load a JSON file.

    Args:
        path (str): path to JSON file.

    Returns:
        Any: parsed JSON content.
    """
    with open(path, "r") as f:
        return json.load(f)


def write_json(path: str, x: Any) -> None:
    """Write an object to a JSON file.

    Args:
        path (str): path to write the JSON file.
        x (Any): JSON-serializable content to write.
    """
    with open(path, "w") as f:
        json.dump(x, f, indent=2)


def read_pickle(path: str) -> Any:
    """Read a pickle file.

    Args:
        path (str): path to pickle file.

    Returns:
        Any: unpickled content.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def write_pickle(path: str, x: Any) -> None:
    """Write an object to a pickle file.

    Args:
        path (str): path to write the pickle file.
        x (Any): content to write.
    """
    with open(path, "wb") as f:
        pickle.dump(x, f)


def read_image(
    path: str,
    mode: Literal["float", "uint8", "pil", "torch", "tensor", "unchanged"] = "float",
    order: Literal["RGB", "RGBA", "BGR", "BGRA"] = "RGB",
) -> Union[np.ndarray, Image.Image, torch.Tensor]:
    """Read an image file into various formats and color modes.

    Args:
        path (str): path to the image file.
        mode (Literal["float", "uint8", "pil", "torch", "tensor", "unchanged"], optional): returned image format. Defaults to "float".
            float: float32 numpy array (integer images scaled to [0, 1]; floating-point values retained);
            uint8: uint8 numpy array, range [0, 255];
            pil: PIL image;
            torch/tensor: float32 torch tensor, with the same scaling as float mode;
            unchanged: numpy array with dtype preserved (after optional channel re-ordering).
        order (Literal["RGB", "RGBA", "BGR", "BGRA"], optional): channel order. Defaults to "RGB".

    Note:
        By default this function will convert RGBA images to white-background RGB images. Use ``order="RGBA"`` to keep the alpha channel.

    Returns:
        Union[np.ndarray, PIL.Image.Image, torch.Tensor]: the image array.
    """
    if mode == "pil":
        from PIL import Image

        return Image.open(path).convert(order)

    if os.path.splitext(path)[1].lower() == ".exr":
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

    import cv2
    import numpy as np

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(f"cannot open image: {path}")

    # cvtColor
    if len(img.shape) == 3:  # ignore if gray scale
        if order in ["RGB", "RGBA"]:
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            elif img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    drop_alpha = img.ndim == 3 and img.shape[-1] == 4 and "A" not in order
    if not drop_alpha and (mode == "unchanged" or (mode == "uint8" and img.dtype == np.uint8)):
        return img

    dtype = img.dtype
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        span = float(limits.max - limits.min)
        # Keep enough precision to round a 16-bit alpha blend back to integer.
        work_dtype = np.float64 if dtype.itemsize >= 4 or (drop_alpha and dtype.itemsize > 1) else np.float32
        img = (img.astype(work_dtype) - float(limits.min)) / span
    if drop_alpha:
        alpha = np.clip(img[..., 3:], 0, 1)
        img = img[..., :3] * alpha + (1 - alpha)

    if mode == "unchanged":
        if np.issubdtype(dtype, np.integer):
            img = np.rint(img * span + limits.min)
        return img.astype(dtype, copy=False)
    if mode == "uint8":
        return np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)
    elif mode == "float":
        return img.astype(np.float32, copy=False)
    elif mode in ["tensor", "torch"]:
        import torch

        return torch.from_numpy(img.astype(np.float32, copy=False))
    else:
        raise ValueError(f"Unknown read_image mode {mode}")


def write_image(
    path: str,
    img: Union[torch.Tensor, np.ndarray, Image.Image],
    order: Literal["RGB", "BGR"] = "RGB",
) -> None:
    """Write an image to disk.

    Args:
        path (str): path to write the image file.
        img (Union[torch.Tensor, np.ndarray, PIL.Image.Image]): image to write.
        order (Literal["RGB", "BGR"], optional): channel order. Defaults to "RGB".
    """
    pil_image_mod = sys.modules.get("PIL.Image")
    if pil_image_mod is not None and isinstance(img, pil_image_mod.Image):
        dir_path = os.path.dirname(path)
        if dir_path != "":
            os.makedirs(dir_path, exist_ok=True)
        img.save(path)
        return

    import cv2
    import numpy as np

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.is_tensor(img):
        img = img.detach().cpu().numpy()

    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)

    if len(img.shape) == 4:
        if img.shape[0] > 1:
            raise ValueError(f"only support saving a single image! current image: {img.shape}")
        img = img[0]

    if len(img.shape) == 3:
        if order == "RGB":
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
            elif img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    dir_path = os.path.dirname(path)
    if dir_path != "" and not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)
    if not cv2.imwrite(path, img):
        raise OSError(f"failed to write image: {path}")


def load_file_from_url(url: str, model_dir: str | None = None, progress: bool = True, file_name: str | None = None) -> str:
    """Download a file from an HTTP URL into a local cache directory if not already present.

    Args:
        url (str): URL to download.
        model_dir (str | None, optional): destination directory. Defaults to PyTorch hub checkpoints dir if torch is available, else ``~/.cache/kiui``.
        progress (bool, optional): whether to show a progress bar (when using torch.hub). Defaults to True.
        file_name (str | None, optional): override filename. Defaults to None.

    Returns:
        str: absolute path to the cached file.
    """
    from urllib.parse import urlparse

    parts = urlparse(url)
    filename = file_name if file_name is not None else os.path.basename(parts.path)

    try:
        from torch.hub import download_url_to_file, get_dir
    except ImportError:
        download_url_to_file = None
        get_dir = None

    if model_dir is None:
        if get_dir is not None:
            model_dir = os.path.join(get_dir(), "checkpoints")
        else:
            model_dir = os.path.join(os.path.expanduser("~"), ".cache", "kiui")

    os.makedirs(model_dir, exist_ok=True)
    cached_file = os.path.abspath(os.path.join(model_dir, filename))

    if not os.path.exists(cached_file):
        print(f'[INFO] Downloading: "{url}" to {cached_file}\n')
        if download_url_to_file is not None:
            download_url_to_file(url, cached_file, hash_prefix=None, progress=progress)
        else:
            from urllib.request import urlretrieve

            urlretrieve(url, cached_file)
    return cached_file


def is_format(f: str, format: Sequence[str]) -> bool:
    """Check whether a file's extension is in a set of formats.

    Args:
        f (str): file name.
        format (Sequence[str]): extensions (both '.jpg' or 'jpg' are accepted).

    Returns:
        bool: True if the file's extension matches.
    """
    ext = os.path.splitext(f)[1].lower()  # include the dot
    return ext in format or ext[1:] in format


def batch_process_files(
    process_fn: Any,
    path: str,
    out_path: str,
    overwrite: bool = False,
    in_format: Sequence[str] = (".jpg", ".jpeg", ".png"),
    out_format: str | None = None,
    image_mode: Literal["float", "uint8", "pil", "torch", "tensor", "unchanged"] = "uint8",
    image_color_order: Literal["RGB", "RGBA", "BGR", "BGRA"] = "RGB",
    **kwargs: Any,
) -> None:
    """Simple wrapper to batch-process a file or directory of files.

    Args:
        process_fn (Callable): process function.
        path (str): path to a file or a directory containing the files to process.
        out_path (str): destination directory for directory inputs, or output file for a single input file.
        overwrite (bool, optional): whether to overwrite existing results. Defaults to False.
        in_format (Sequence[str], optional): input file formats. Defaults to (".jpg", ".jpeg", ".png").
        out_format (str | None, optional): output file format. Defaults to None.
        image_mode (str, optional): for images, the mode to read. Defaults to 'uint8'.
        image_color_order (str, optional): for images, the color order. Defaults to "RGB".
    """
    input_is_dir = os.path.isdir(path)
    if input_is_dir:
        file_paths = [f for f in glob.glob(os.path.join(path, "*")) if os.path.isfile(f) and is_format(f, in_format)]
    else:
        file_paths = [path]

    output_is_dir = input_is_dir or os.path.isdir(out_path)
    output_dir = out_path if output_is_dir else os.path.dirname(out_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        from tqdm import tqdm

        iterator = tqdm(file_paths)
    except ImportError:
        iterator = file_paths

    for file_path in iterator:
        file_out_path = os.path.join(out_path, os.path.basename(file_path)) if output_is_dir else out_path
        if out_format is not None:
            file_out_path = os.path.splitext(file_out_path)[0] + out_format

        try:
            if os.path.exists(file_out_path) and not overwrite:
                print(f"[INFO] ignoring {file_path} --> {file_out_path}")
                continue

            # dispatch loader
            if is_format(file_path, [".jpg", ".jpeg", ".png"]):
                data = read_image(file_path, mode=image_mode, order=image_color_order)
            elif is_format(file_path, [".ply", ".obj", ".glb", ".gltf"]):
                from kiui.mesh import Mesh

                data = Mesh.load(file_path)
            else:
                with open(file_path, "r") as f:
                    data = f.read()

            # process
            output = process_fn(data, **kwargs)

            # dispatch writer
            if is_format(file_out_path, [".jpg", ".jpeg", ".png"]):
                write_image(file_out_path, output, order="BGR" if image_color_order in ("BGR", "BGRA") else "RGB")
            elif is_format(file_out_path, [".ply", ".obj", ".glb", ".gltf"]):
                output.write(file_out_path)
            elif is_format(file_out_path, [".npy"]):
                import numpy as np

                np.save(file_out_path, output)
            else:
                with open(file_out_path, "w") as f:
                    f.write(output)

        except Exception as e:
            print(f"[ERROR] when processing {file_path} --> {file_out_path}")
            print(e)
