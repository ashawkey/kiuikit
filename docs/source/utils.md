# Utils

A set of utility functions.
All of the functions can be imported from `kiui` directly.

### Examples

```python
import kiui

x = kiui.read_image('image.png')
kiui.lo(x)
```

For integer images, `read_image(..., mode="float")` scales the full input dtype range to `[0, 1]`, including 16-bit PNGs. Floating-point inputs (e.g. HDR or metric depth) keep their values. Use `mode="unchanged"` to preserve the dtype, and `order="RGBA"` to retain an existing alpha channel instead of compositing onto white.

`batch_process_files` treats a directory input as a batch even when it contains only one matching file. Its output is a directory containing one result per input basename.

### API

.. automodule:: kiui.utils
   :members: