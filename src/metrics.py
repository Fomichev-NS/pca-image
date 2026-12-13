import numpy as np
import scipy

def norm(A, Ak, norm='fro'):
    A_calc = A.copy()
    Ak_calc = Ak.copy()
    return np.linalg.norm(A_calc - Ak_calc, ord=norm)


def mse(A, Ak):
    A_calc = A.copy()
    Ak_calc = Ak.copy()
    return np.mean((A_calc - Ak_calc) ** 2)


def edge_mse(A, Ak, mask):
    return np.mean((A[mask.astype(bool)] - Ak[mask.astype(bool)]) ** 2)

def covar(A, B):
    Af = A.astype(float)
    Bf = B.astype(float)
    mn_a = np.mean(Af)
    mn_b = np.mean(Bf)

    return np.mean(((Af - mn_a) * (Bf - mn_b)))

def corr_pirson(A, B):
    Af = A.astype(float)
    Bf = B.astype(float)
    mn_a = np.mean(Af)
    mn_b = np.mean(Bf)

    return 2 * np.mean((((Af - mn_a) * (Bf - mn_b)) + 1) / (np.var(Af)**2  +  np.var(Bf) + 1))


def sobel(A):
    A_sob = A.astype(float)
    Gx = scipy.ndimage.sobel(A_sob, axis=1)
    Gy = scipy .ndimage.sobel(A_sob, axis=0)
    G = np.hypot(Gx, Gy)
    return G


def epi(A, Ak):
    G = sobel(A)
    Gk = sobel(Ak)
    return corr_pirson(G, Gk)


def grad_by_diff(A):
    A_diff = A.astype(float)
    Ax = np.diff(A_diff, axis=1)[:-1, :]
    Ay = np.diff(A_diff, axis=0)[:, :-1]
    return Ax, Ay

def beijing_epi(A, Ak):
    Ax, Ay = grad_by_diff(A)
    Akx, Aky = grad_by_diff(Ak)
    T = np.sum(np.abs(Ax, out=Ax) + np.abs(Ay, out=Ay))
    Tk = np.sum(np.abs(Akx, out=Akx) + np.abs(Aky, out=Aky))
    return (Tk + 1) / (T + 1)

def structure(A, Ak, step=11):
    x, y = A.shape[:2]
    total_pixels = x * y
    total_score = 0.0

    for i in range(0, x, step):
        for j in range(0, y, step):
            patch_a = A[i: i + step, j: j + step]
            patch_ak = Ak[i: i + step, j: j + step]

            weight = patch_a.size / total_pixels

            r = corr_pirson(patch_a, patch_ak)
            total_score += weight * (1 - r) ** 2

    return total_score

def corrs_colors_error(A_r, A_g, A_b, Ak_r, Ak_g, Ak_b):
    result = 0
    result += (corr_pirson(A_r, A_g) - corr_pirson(Ak_r, Ak_g))**2
    result += (corr_pirson(A_r, A_b) - corr_pirson(Ak_r, Ak_b))**2
    result += (corr_pirson(A_b, A_g) - corr_pirson(Ak_b, Ak_g))**2
    return result / 3