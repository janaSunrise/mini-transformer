from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DEST = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"


def main() -> None:
    if DEST.exists():
        if sha256(DEST.read_bytes()).hexdigest() != SHA256:
            raise SystemExit(f"Checksum mismatch. Move {DEST} aside before downloading again.")
        print(f"Already verified {DEST}")
        return

    try:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    except OSError as error:
        raise SystemExit(f"Could not download Tiny Shakespeare. {error}") from error

    if sha256(data).hexdigest() != SHA256:
        raise SystemExit("Tiny Shakespeare checksum mismatch. No file saved.")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(data)
    print(f"Saved {len(data):,} bytes to {DEST}")


if __name__ == "__main__":
    main()
