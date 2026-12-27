"""Model-free smoke test for the baseline native module and checked array API."""

import numpy as np
import _tiger_core as tiger


def main():
    caps = tiger.hardware()
    packed = np.zeros((1, 18), dtype=np.uint8)
    packed[0, 1] = 0x3C
    x = np.ones(32, dtype=np.float32)
    out = np.zeros(1, dtype=np.float32)
    tiger.gemv_scalar(packed, x, out)
    np.testing.assert_array_equal(out, [-256])
    print("Scalar Q4_0 and native array interface OK")
    print("SIMD capabilities:", {name: caps[name] for name in ("avx2", "avx512", "vnni")})


if __name__ == "__main__":
    main()
