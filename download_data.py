import os
import urllib.request

DATA_DIR = "data"

FILES = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

EXPECTED_MIN_BYTES = 1_000_000


def download(name, url):
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > EXPECTED_MIN_BYTES:
        print("[skip] %s already exists (%.1f MB)" % (name, os.path.getsize(path) / 1e6))
        return path

    print("[get ] %s" % url)
    urllib.request.urlretrieve(url, path)
    size = os.path.getsize(path)
    if size < EXPECTED_MIN_BYTES:
        raise RuntimeError("Download looks too small (%d bytes). Delete %s and try again." % (size, path))
    print("[ok  ] %s saved (%.1f MB)" % (name, size / 1e6))
    return path


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, url in FILES.items():
        download(name, url)
    print("\nDone. Data folder:", os.path.abspath(DATA_DIR))


if __name__ == "__main__":
    main()


