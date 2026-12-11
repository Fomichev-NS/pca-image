from __future__ import annotations
from pathlib import Path
from abc import ABC, abstractmethod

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
            plt.title(f'Изображение c {k} направлениями')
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
        self.U = self.U[:, :self.num_of_dir]
        self.Vt = self.Vt[:self.num_of_dir, :]
        self.S = self.S[:self.num_of_dir]

    def __repr__(self):
        return f"U:{self.U.shape}  S:{self.S.shape}  Vt{self.Vt.shape} k:{self.num_of_dir}"

    def number_of_entries(self):
        return self.U.size + self.Vt.size + self.S.size

