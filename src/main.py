from PIL import Image
import numpy as np
from pathlib import Path
import metrics # mse, edge_mse, norm, epi, beijing_epi, structure
from src.compression import CompressionGlobalSVD, Drawer, CompressionBlockSVD
from src.constants import ROOT_DIR, IMAGE_RGB_PATH, IMAGE_L_PATH, K_VALUE, IMAGE_RGB_WITH_MASK_PATH, BINARY_MASK, NUMBER_OF_ITERATION

# gray real low rank picture
# img = Image.open(IMAGE_L_PATH)
# gray = img.convert("L")
#
# gray_arr = np.array(gray)
# my_compress = CompressionGlobalSVD(gray_arr)
# # my_compress.num_of_dir = K_VALUE
# my_compress.compress()
# my_drawer = Drawer(kind='PIL', mode='L')
# print(my_compress)
# my_drawer.draw(my_compress.Ak, my_compress.num_of_dir)
#
#
# print(f"GlobalSVD, k = {K_VALUE}",
#     f"mse: {metrics.mse(my_compress.A, my_compress.Ak)}",
#     # f"edge_mse: {metrics.edge_mse(my_compress.A, my_compress.Ak)}",
#     f"epi: {metrics.epi(my_compress.A, my_compress.Ak)}",
#     f"beijing_epi: {metrics.beijing_epi(my_compress.A, my_compress.Ak)}",
#     f"error of structure: {metrics.structure(my_compress.A, my_compress.Ak)}",
#     sep="\n"
# )



# RGB with mask

# img = np.array(Image.open(IMAGE_RGB_WITH_MASK_PATH).convert('RGB'))
# mask = np.array(Image.open(BINARY_MASK).convert('L'))
# mask = np.where(mask == 0, 255, 0)
#
# img_red, img_green, img_blue = img[:, :, 0], img[:, :, 1], img[:, :, 2]
#
# my_compress_for_red = CompressionGlobalSVD(img_red)
# my_compress_for_green = CompressionGlobalSVD(img_green)
# my_compress_for_blue = CompressionGlobalSVD(img_blue)
#
# my_compress_for_red.num_of_dir = K_VALUE
# my_compress_for_blue.num_of_dir = K_VALUE
# my_compress_for_green.num_of_dir = K_VALUE
#
# my_compress_for_green.compress()
# my_compress_for_red.compress()
# my_compress_for_blue.compress()
#
# my_drawer = Drawer(pltsize=(10, 16), kind='PIL', mode='RGB')
#
# red_int = np.clip(my_compress_for_red.Ak, 0, 255).astype(np.uint8)
# green_int = np.clip(my_compress_for_green.Ak, 0, 255).astype(np.uint8)
# blue_int = np.clip(my_compress_for_blue.Ak, 0, 255).astype(np.uint8)
#
# img_k = np.stack([red_int, green_int, blue_int], axis=-1)
# my_drawer.draw(img_k, K_VALUE)
#
# channels = {
#     "RED": my_compress_for_red,
#     "GREEN": my_compress_for_green,
#     "BLUE": my_compress_for_blue,
# }
#
#
#
# for color, comp in channels.items():
#     print(
#         f"GlobalSVD for {color} part, k = {K_VALUE}, var within {color} : {np.var(comp.A)}",
#         f"mse: {metrics.mse(comp.A, comp.Ak)}",
#         f"edge_mse: {metrics.edge_mse(comp.A, comp.Ak, mask)}",
#         f"epi: {metrics.epi(comp.A, comp.Ak)}",
#         f"beijing_epi: {metrics.beijing_epi(comp.A, comp.Ak)}",
#         f"error of structure: {metrics.structure(comp.A, comp.Ak)}",
#         sep="\n"
#     )
#     print()
# print(f'{metrics.corrs_colors_error(my_compress_for_red.A, my_compress_for_green.A, my_compress_for_blue.A, my_compress_for_red.Ak, my_compress_for_green.Ak, my_compress_for_blue.Ak)}')
# res = img.size - my_compress_for_red.number_of_entries() - my_compress_for_green.number_of_entries() - my_compress_for_blue.number_of_entries()
# print(f"С помощью сжатия сэкономлено {res} элементов или {res*8} бит")
# print(f"в {img.size / (my_compress_for_red.number_of_entries() + my_compress_for_green.number_of_entries() + my_compress_for_blue.number_of_entries())} раз(а) меньше хранить эл-ов")

# RGB, same photo k = 50





# rgb with 1920 on 1080

# img = Image.open(IMAGE_L_PATH)
# arr = np.array(img)
from math import ceil

# def separate(A, w, h):
#     x, y = A.shape[:2]
#     A_sep = [[i for i in range(ceil(x / w))] for o in range(ceil(y / h))]
#     for j in range(0, y, h):
#         for i in range(0, x, w):
#             A_sep[ceil(j / h)][ceil(i / w)] = A[i: i + w, j: j + h]
#             print(A_sep)
#
#     return np.array(A_sep)
#
A = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
# print(A, '\n', separate(A, 2, 2).shape)

img = Image.open(ROOT_DIR / 'data' / 'not_compressed.jpg')
arr = np.array(img)
img = Image.fromarray(arr[:1080])
img.save(ROOT_DIR / 'data' / 'picture_RGB_hard.jpg')