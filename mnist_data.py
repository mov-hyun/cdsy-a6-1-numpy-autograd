"""표준 라이브러리로 MNIST 압축 파일을 확보하고 IDX(UBYTE)를 직접 파싱한다."""
import gzip
import hashlib
import math
from pathlib import Path
import struct
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

MIRRORS = ("https://ossci-datasets.s3.amazonaws.com/mnist/",
           "https://storage.googleapis.com/cvdf-datasets/mnist/")
# 압축본의 공개 MD5 식별값. 데이터 출처와 목록은 README에 기록한다.
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def obtain(folder, filename):
    path = Path(folder) / filename
    expected = FILES[filename]
    if path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for base in MIRRORS:
        try:
            with urlopen(base + filename, timeout=45) as response:
                raw = response.read()
            if hashlib.md5(raw).hexdigest() != expected:
                raise ValueError("압축 파일 체크섬 불일치")
            path.write_bytes(raw)
            return path
        except (URLError, OSError, ValueError) as exc:
            errors.append(f"{base}: {exc}")
    raise RuntimeError(f"{filename} 다운로드 실패: " + " | ".join(errors))


def parse_idx(raw):
    if len(raw) < 4:
        raise ValueError("IDX 헤더가 너무 짧습니다.")
    magic, = struct.unpack_from(">I", raw)
    if magic not in (2049, 2051):
        raise ValueError(f"예상하지 않은 IDX 매직 넘버: {magic}")
    dims = magic & 255
    offset = 4 * (1 + dims)
    if len(raw) < offset:
        raise ValueError("IDX 차원 헤더가 잘렸습니다.")
    shape = struct.unpack_from(">" + "I" * dims, raw, 4)
    if not all(shape) or len(raw) - offset != math.prod(shape):
        raise ValueError("IDX 헤더와 실제 데이터 길이가 다릅니다.")
    return np.frombuffer(raw, dtype=np.uint8, offset=offset).reshape(shape)


def read_pair(image_path, label_path):
    with gzip.open(image_path, "rb") as f:
        images = parse_idx(f.read())
    with gzip.open(label_path, "rb") as f:
        labels = parse_idx(f.read())
    if images.ndim != 3 or labels.ndim != 1 or len(images) != len(labels) or labels.max() > 9:
        raise ValueError("이미지와 레이블의 형식·개수·범위를 확인하세요.")
    return images.reshape(len(images), -1), labels


def load_split(folder, split):
    if split not in ("train", "t10k"):
        raise ValueError("split은 train 또는 t10k여야 합니다.")
    return read_pair(obtain(folder, f"{split}-images-idx3-ubyte.gz"),
                     obtain(folder, f"{split}-labels-idx1-ubyte.gz"))


def batches(x, y, size, rng=None):
    """마지막 짧은 배치도 보존한다. uint8 원본을 배치 단위로만 실수로 변환한다."""
    if size < 1 or len(x) != len(y) or len(y) == 0:
        raise ValueError("배치 크기와 데이터 개수를 확인하세요.")
    order = rng.permutation(len(y)) if rng is not None else np.arange(len(y))
    for start in range(0, len(y), size):
        i = order[start:start + size]
        yield x[i].astype(np.float64) / 255, y[i]


def split_indices(total, train_count, validation_count, seed):
    if min(train_count, validation_count) < 1 or train_count + validation_count > total:
        raise ValueError("분리할 표본 수를 확인하세요.")
    idx = np.random.default_rng(seed).permutation(total)
    return idx[:train_count], idx[train_count:train_count + validation_count]
