from __future__ import annotations
from pathlib import Path
from abc import ABC, abstractmethod
from math import ceil

from notebooks.notebook_main import total_energy
from src.constants import IMAGE_RESULT_PATH

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

class Drawer:
    def __init__(self, pltsize=(16,9), kind='matplotlib', mode='RGB'):
        self.size = pltsize
        self.kind = kind
        self.mode = mode

    def draw(self, A, k):
        if self.kind == 'matplotlib':
            plt.figure(figsize=self.size)
            if self.mode == 'L':

                plt.imshow(A, cmap='gray')
            else:
                plt.imshow(A)

            plt.axis(False)
            plt.title(f'Изображение ранга {k}')
            plt.show()
        elif self.kind == 'PIL':
            img = Image.fromarray(A)
            img.show()
    def save(self, A, name):
        img = Image.fromarray(A)
        img.save(IMAGE_RESULT_PATH / name)




class CompressionGlobalSVD:

    def __init__(self, A):
        self.A = A
        self.U, self.S, self.Vt = np.linalg.svd(A, full_matrices=False)

        self._num_of_dir = self.S.size

    @property
    def num_of_dir(self):

        return self._num_of_dir

    @num_of_dir.setter
    def num_of_dir(self, k):
        if k <= 0:
            raise ValueError('Кол-во направлений должно быть больше нуля')
        if k > self.num_of_dir:
            raise ValueError("SVD не умеет создавать направления, k < прошлого кол-ва направлений")
        self._num_of_dir = k

    @property
    def Ak(self):
        return (self.U * self.S) @ self.Vt

    def compress(self):
        k = self.num_of_dir
        self.U = self.U[:, :k]
        self.Vt = self.Vt[:k, :]
        self.S = self.S[:k]

    def __repr__(self):
        return f"U:{self.U.shape}  S:{self.S.shape}  Vt{self.Vt.shape} k:{self.num_of_dir}"

    def number_of_entries(self):
        return self.U.size + self.Vt.size + self.S.size


class CompressionBlockSVD:

    def __init__(self, A, w=64, h=64, num_of_dir=33):
        assert min(w, h) >= num_of_dir, "нет смысла сжимать меньше, чем максимально возможный ранг А"
        self.A = A
        self._num_of_dir = num_of_dir
        self.w = w
        self.h = h


    @property
    def Ak(self):
        Ak = np.zeros_like(self.A).astype(float)
        x, y = self.A.shape[:2]
        size = 0
        for j in range(0, y, self.h):
            for i in range(0, x, self.w):
                U, S, Vt = np.linalg.svd(self.A[i: i + self.w, j: j + self.h])
                # print(f"A:{Ak} \n"
                #       f"U: {U} \n"
                #       f"S: {S} \n"
                #       f"Vt: {Vt} \n")
                U, S, Vt = self.compress(U, S, Vt)
                # print(f"после сжатия")
                # print(f"U: {U} \n"
                #       f"S: {S} \n"
                #       f"Vt: {Vt} \n")
                size += U.size + Vt.size + S.size
                Ak[i: i + self.w, j: j + self.h] = (U * S) @ Vt
        return Ak, size

    def compress(self, U, S, Vt):
        k = self.num_of_dir
        U = U[:, :k]
        Vt = Vt[:k, :]
        S = S[:k]
        return U, S, Vt
    @property
    def num_of_dir(self):

        return self._num_of_dir

    @num_of_dir.setter
    def num_of_dir(self, k):
        if k <= 0:
            raise ValueError('Кол-во направлений должно быть больше нуля')
        if k > self.num_of_dir:
            raise ValueError("SVD не умеет создавать направления, k < прошлого кол-ва направлений")
        self._num_of_dir = k



class CompressionAdaptiveRankBlockSVD:

    def __init__(self, A, w=64, h=64, threshold=0.85):
        assert threshold <= 1
        self.threshold = threshold
        self.A = A
        self.w = w
        self.h = h


    @property
    def Ak(self):
        Ak = np.zeros_like(self.A).astype(float)
        x, y = self.A.shape[:2]
        size = 0
        for j in range(0, y, self.h):
            for i in range(0, x, self.w):
                U, S, Vt = np.linalg.svd(self.A[i: i + self.w, j: j + self.h])
                print(f"A:{Ak} \n"
                      f"U: {U} \n"
                      f"S: {S} \n"
                      f"Vt: {Vt} \n")
                U, S, Vt = self.compress(U, S, Vt)
                print(f"после сжатия")
                print(f"U: {U} \n"
                      f"S: {S} \n"
                      f"Vt: {Vt} \n")
                size += U.size + Vt.size + S.size
                Ak[i: i + self.w, j: j + self.h] = (U * S) @ Vt
        return Ak, size

    def compress(self, U, S, Vt):
        energy = S ** 2
        total_energy = np.sum(energy)

        if total_energy == 0:
            return U[:, :1], S[:1], Vt[:1, :]

        cumulative_ratio = np.cumsum(energy) / total_energy

        k = int(np.searchsorted(cumulative_ratio, self.threshold)) + 1
        k = min(k, len(S))

        return U[:, :k], S[:k], Vt[:k, :]