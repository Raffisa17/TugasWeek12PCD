
import cv2
import numpy as np
import matplotlib.pyplot as plt
import heapq

from collections import Counter
from fractions import Fraction
from pathlib import Path


def comparison(a, b, title):
    plt.close("all")
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    for x, im, name in zip(ax, [a, b], ["Original Grayscale", title]):
        x.imshow(im, cmap="gray", vmin=0, vmax=255,
                 interpolation="nearest")
        x.set_title(name)
        x.axis("off")

    plt.tight_layout()
    plt.show(block=True)


def probabilities(img):
    return np.bincount(img.ravel(), minlength=256) / img.size


def entropy(img):
    p = probabilities(img)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def entropy_information(img):
    p = probabilities(img)
    info = -np.log2(np.maximum(p, 1e-15))[img]

    print("\n===== ENTROPY AND INFORMATION =====")
    print(f"Entropy: {entropy(img):.4f} bits/pixel")

    comparison(img, info * 255 / max(info.max(), 1),
               "Information Map")


def huffman_codes(img):
    heap = [[f, [p, ""]] for p, f in
            Counter(img.ravel().tolist()).items()]

    heapq.heapify(heap)

    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)

        for x in a[1:]:
            x[1] = "0" + x[1]

        for x in b[1:]:
            x[1] = "1" + x[1]

        heapq.heappush(heap, [a[0]+b[0]] + a[1:] + b[1:])

    return {p: c or "0" for p, c in heap[0][1:]}


def report(original, compressed):
    print(f"Original Size: {original} bits")
    print(f"Compressed Size: {compressed} bits")
    print(f"Compression Ratio: {original/compressed:.4f}:1")
    print(f"Space Saving: {(1-compressed/original)*100:.2f}%")


def redundancy(img):
    codes = huffman_codes(img)
    lengths = np.array([len(codes.get(i, "")) for i in range(256)])

    L = np.mean(lengths[img])
    H = entropy(img)

    print("\n===== CODING REDUNDANCY =====")
    print(f"Entropy: {H:.4f} bits/pixel")
    print(f"Average Length: {L:.4f} bits/pixel")
    print(f"Redundancy: {L-H:.4f} bits/pixel")
    print(f"Efficiency: {H/L*100:.2f}%")
    print(f"Compression Ratio: {8/L:.4f}:1")

    comparison(img, lengths[img]*255/lengths.max(),
               "Code Length Map")


def huffman(img):
    print("\n===== HUFFMAN CODING =====", flush=True)

    codes = huffman_codes(img)
    encoded = "".join(codes[p] for p in img.ravel())

    reverse = {c: p for p, c in codes.items()}
    decoded, current = [], ""

    for bit in encoded:
        current += bit

        if current in reverse:
            decoded.append(reverse[current])
            current = ""

    result = np.array(decoded, dtype=np.uint8).reshape(img.shape)

    print("Encoded Sample:", encoded[:100])
    report(img.size*8, len(encoded))
    print("Lossless:", np.array_equal(img, result))

    comparison(img, result, "Huffman Decoded")


def arithmetic(img):
    print("\n===== ARITHMETIC CODING =====")

    sample = cv2.resize(img, (4, 4), interpolation=cv2.INTER_AREA)
    data = sample.ravel().tolist()

    print("Original Matrix:\n", sample)

    intervals = {}
    start = Fraction(0)

    for p, f in sorted(Counter(data).items()):
        end = start + Fraction(f, len(data))
        intervals[p] = (start, end)
        start = end

    low, high = Fraction(0), Fraction(1)

    for p in data:
        a, b = intervals[p]
        width = high - low
        low, high = low + width*a, low + width*b

    for bits in range(1, 129):
        x = low * 2**bits
        n = -(-x.numerator // x.denominator)
        value = Fraction(n, 2**bits)

        if low <= value < high:
            break
    else:
        raise ValueError("Encoding gagal")

    binary = format(n, f"0{bits}b")
    decoded = []
    code = Fraction(int(binary, 2), 2**bits)

    for _ in data:
        for p, (a, b) in intervals.items():
            if a <= code < b:
                decoded.append(p)
                code = (code-a)/(b-a)
                break
        else:
            raise ValueError("Decoding gagal")

    result = np.array(decoded, dtype=np.uint8).reshape(4, 4)

    print("Encoded Value:", float(value))
    print("Binary Code:", binary)
    print("Decoded Matrix:\n", result)

    report(sample.size*8, bits)
    print("Lossless:", np.array_equal(sample, result))

    fig, ax = plt.subplots(1, 3, figsize=(12, 5))

    for x, im, title in zip(
        ax,
        [img, sample, result],
        ["Original Image", "Sample 4x4", "Arithmetic Decoded"]
    ):
        x.imshow(im, cmap="gray", vmin=0, vmax=255,
                 interpolation="nearest")
        x.set_title(title)
        x.set_xticks([])
        x.set_yticks([])

    for x, im in zip(ax[1:], [sample, result]):
        for i in range(4):
            for j in range(4):
                x.text(j, i, str(im[i, j]),
                       ha="center", va="center",
                       color="white" if im[i, j] < 128 else "black")

    plt.tight_layout()
    plt.show()
    
def dct(img):
    print("\n===== DCT COMPRESSION =====")

    quality = int(input("Quality (1-100): "))

    if not 1 <= quality <= 100:
        print("Quality tidak valid!")
        return

    ok, encoded = cv2.imencode(
        ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not ok:
        raise ValueError("JPEG encoding gagal")

    result = cv2.imdecode(encoded, 0)

    mse = np.mean((img.astype(float)-result.astype(float))**2)
    psnr = float("inf") if mse == 0 else 10*np.log10(255**2/mse)

    report(img.size*8, encoded.nbytes*8)
    print(f"MSE: {mse:.4f}")
    print(f"PSNR: {psnr:.4f} dB")

    comparison(img, result, "DCT Compression")


def main():
    path = Path(__file__).resolve().parent / "gambar.jpg"
    img = cv2.imread(str(path), 0)

    if img is None:
        print("Gambar tidak ditemukan!")
        return

    print("Gambar berhasil dimuat!")
    print("Ukuran gambar:", img.shape)

    menus = {
        "1": entropy_information,
        "2": redundancy,
        "3": huffman,
        "4": arithmetic,
        "5": dct
    }

    while True:
        print("\n================================")
        print("       IMAGE COMPRESSION")
        print("================================")
        print("1. Entropy and Information")
        print("2. Coding Redundancy")
        print("3. Huffman Coding")
        print("4. Arithmetic Coding")
        print("5. DCT Compression")
        print("0. Exit")
        print("================================")

        choice = input("Pilih menu: ").strip()

        if choice == "0":
            print("Program selesai.")
            break

        elif choice in menus:
            try:
                print("Menjalankan menu", choice, flush=True)
                menus[choice](img)
            except Exception as e:
                print("Error:", e, flush=True)

        else:
            print("Menu tidak valid!")


if __name__ == "__main__":
    main()
