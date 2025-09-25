# app.py
from flask import Flask, render_template, request, send_file, redirect, url_for, flash
import io, json, struct, math, random
import numpy as np
from typing import Tuple, List

app = Flask(__name__)
app.secret_key = "replace-with-a-random-secret"  # untuk flash messages

# ---------- Helper: alphabet conversions ----------
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {c:i for i,c in enumerate(ALPHABET)}
I2A = {i:c for i,c in enumerate(ALPHABET)}

def sanitize_letters(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalpha())

def group5(s: str) -> str:
    return " ".join(s[i:i+5] for i in range(0,len(s),5))

def ensure_upper_letters_key(key: str) -> str:
    return sanitize_letters(key)

# ---------- Modular arithmetic ----------
def egcd(a:int, b:int):
    if b==0:
        return (1,0,a)
    x,y,g = egcd(b, a % b)
    return (y, x - (a//b)*y, g)

def modinv(a:int, m:int):
    x,y,g = egcd(a, m)
    if g != 1:
        raise ValueError(f"No modular inverse for {a} mod {m} (gcd={g})")
    return x % m

# ---------- Cipher implementations: Text (A-Z) versions ----------

# Shift (Caesar) - text
def shift_encrypt_text(plaintext: str, k:int) -> str:
    pts = sanitize_letters(plaintext)
    out = []
    k = k % 26
    for ch in pts:
        out.append(I2A[(A2I[ch] + k) % 26])
    return "".join(out)

def shift_decrypt_text(ciphertext: str, k:int) -> str:
    pts = sanitize_letters(ciphertext)
    out = []
    k = k % 26
    for ch in pts:
        out.append(I2A[(A2I[ch] - k) % 26])
    return "".join(out)

# Substitution - text
def substitution_encrypt_text(plaintext: str, key26: str) -> str:
    # key26 must be 26-letter permutation
    key = ensure_upper_letters_key(key26)
    if len(key) != 26 or len(set(key)) != 26:
        raise ValueError("Substitution key harus 26 huruf unik (permutation).")
    mapping = {ALPHABET[i]: key[i] for i in range(26)}
    pts = sanitize_letters(plaintext)
    return "".join(mapping[ch] for ch in pts)

def substitution_decrypt_text(ciphertext: str, key26: str) -> str:
    key = ensure_upper_letters_key(key26)
    if len(key) != 26 or len(set(key)) != 26:
        raise ValueError("Substitution key harus 26 huruf unik (permutation).")
    inv = {key[i]: ALPHABET[i] for i in range(26)}
    cts = sanitize_letters(ciphertext)
    return "".join(inv[ch] for ch in cts)

# Affine - text
def affine_encrypt_text(plaintext: str, a:int, b:int) -> str:
    pts = sanitize_letters(plaintext)
    if math.gcd(a,26) != 1:
        raise ValueError("Affine a harus invertibel mod 26 (gcd(a,26)=1).")
    out = []
    for ch in pts:
        x = A2I[ch]
        out.append(I2A[(a*x + b) % 26])
    return "".join(out)

def affine_decrypt_text(ciphertext: str, a:int, b:int) -> str:
    if math.gcd(a,26) != 1:
        raise ValueError("Affine a harus invertibel mod 26 (gcd(a,26)=1).")
    a_inv = modinv(a, 26)
    cts = sanitize_letters(ciphertext)
    out=[]
    for ch in cts:
        y = A2I[ch]
        out.append(I2A[(a_inv*(y - b)) % 26])
    return "".join(out)

# Vigenere - text (only letters, other removed)
def vigenere_encrypt_text(plaintext: str, key: str) -> str:
    pts = sanitize_letters(plaintext)
    k = ensure_upper_letters_key(key)
    if len(k) == 0:
        raise ValueError("Kunci Vigenere harus berisi huruf A-Z.")
    out=[]
    for i,ch in enumerate(pts):
        ki = A2I[k[i % len(k)]]
        out.append(I2A[(A2I[ch] + ki) % 26])
    return "".join(out)

def vigenere_decrypt_text(ciphertext: str, key: str) -> str:
    cts = sanitize_letters(ciphertext)
    k = ensure_upper_letters_key(key)
    if len(k) == 0:
        raise ValueError("Kunci Vigenere harus berisi huruf A-Z.")
    out=[]
    for i,ch in enumerate(cts):
        ki = A2I[k[i % len(k)]]
        out.append(I2A[(A2I[ch] - ki) % 26])
    return "".join(out)

# Hill - text (matrix mod 26)
def parse_matrix_from_key_text(keystr: str) -> np.ndarray:
    # Key format: size; a11,a12,... (row-major)
    # Examples: "2;3,3,2,5" => 2x2 matrix [[3,3],[2,5]]
    if ";" not in keystr:
        raise ValueError("Format kunci Hill harus 'n; a11,a12,...' mis: '2;3,3,2,5'")
    parts = keystr.split(";",1)
    n = int(parts[0].strip())
    nums = [int(x.strip()) for x in parts[1].strip().split(",") if x.strip()!='']
    if len(nums) != n*n:
        raise ValueError(f"Kunci Hill ukuran {n}x{n} memerlukan {n*n} angka.")
    M = np.array(nums, dtype=int).reshape((n,n))
    return M

def matrix_mod_det(mat: np.ndarray, mod:int) -> int:
    # compute determinant as integer and mod it
    from copy import deepcopy
    m = deepcopy(mat).astype(int)
    n = m.shape[0]
    det = 1
    for i in range(n):
        # find pivot
        pivot = None
        for r in range(i,n):
            if m[r,i] % mod != 0:
                pivot = r
                break
        if pivot is None:
            return 0
        if pivot != i:
            # swap rows
            m[[i,pivot]] = m[[pivot,i]]
            det = -det
        det = (det * (m[i,i] % mod)) % mod
        inv_pivot = modinv(int(m[i,i] % mod), mod)
        # eliminate
        for r in range(i+1, n):
            factor = (m[r,i] * inv_pivot) % mod
            m[r,i:] = (m[r,i:] - factor * m[i,i:]) % mod
    return int(det % mod)

def matrix_mod_inverse(mat: np.ndarray, mod:int) -> np.ndarray:
    # Uses adjugate / determinant method (integer arithmetic)
    n = mat.shape[0]
    det = int(round(np.linalg.det(mat)))  # small matrices ok
    det_mod = det % mod
    if math.gcd(det_mod, mod) != 1:
        raise ValueError(f"Determinant {det_mod} tidak invertibel mod {mod}.")
    det_inv = modinv(det_mod, mod)
    # compute matrix of cofactors (adjugate)
    adj = np.zeros((n,n), dtype=int)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(mat, i, axis=0), j, axis=1)
            cofactor = int(round(np.linalg.det(minor))) * ((-1)**(i+j))
            adj[j,i] = cofactor % mod  # transpose here
    inv = (det_inv * adj) % mod
    return inv.astype(int)

def hill_encrypt_text(plaintext: str, keystr: str) -> str:
    M = parse_matrix_from_key_text(keystr)
    n = M.shape[0]
    mod = 26
    # check invertibility
    det = matrix_mod_det(M, mod)
    if math.gcd(det, mod) != 1:
        raise ValueError("Matriks kunci Hill tidak invertibel modulo 26.")
    pts = sanitize_letters(plaintext)
    # pad with 'X' if needed
    pad_len = (-len(pts)) % n
    pts_padded = pts + ("X" * pad_len)
    out=[]
    for i in range(0, len(pts_padded), n):
        block = pts_padded[i:i+n]
        vec = np.array([A2I[ch] for ch in block], dtype=int)
        res = (M.dot(vec) % mod)
        out += [I2A[int(x)] for x in res]
    return "".join(out)

def hill_decrypt_text(ciphertext: str, keystr: str) -> str:
    M = parse_matrix_from_key_text(keystr)
    n = M.shape[0]
    mod = 26
    det = matrix_mod_det(M, mod)
    if math.gcd(det, mod) != 1:
        raise ValueError("Matriks kunci Hill tidak invertibel modulo 26.")
    minv = matrix_mod_inverse(M, mod)
    cts = sanitize_letters(ciphertext)
    if len(cts) % n != 0:
        raise ValueError("Panjang cipher tidak kelipatan ukuran matriks kunci.")
    out=[]
    for i in range(0, len(cts), n):
        block = cts[i:i+n]
        vec = np.array([A2I[ch] for ch in block], dtype=int)
        res = (minv.dot(vec) % mod)
        out += [I2A[int(x)] for x in res]
    return "".join(out)

# Permutation - text
def permutation_encrypt_text(plaintext: str, perm_key: str) -> str:
    # perm_key can be either 26-letter permutation OR comma list of indices 0..25
    pts = sanitize_letters(plaintext)
    # if perm_key looks like letters:
    key = ensure_upper_letters_key(perm_key)
    if len(key) == 26 and len(set(key))==26:
        mapping = {ALPHABET[i]: key[i] for i in range(26)}
        return "".join(mapping[ch] for ch in pts)
    else:
        # try parse indices
        parts = [p.strip() for p in perm_key.split(",") if p.strip()!='']
        if len(parts) != 26:
            raise ValueError("Permutation key harus 26 angka indeks (0..25) dipisah koma atau 26 huruf.")
        perm = [int(x) for x in parts]
        if set(perm) != set(range(26)):
            raise ValueError("Permutation indeks harus permutasi 0..25.")
        out = []
        for ch in pts:
            idx = A2I[ch]
            out.append(I2A[perm[idx]])
        return "".join(out)

def permutation_decrypt_text(ciphertext: str, perm_key: str) -> str:
    key = ensure_upper_letters_key(perm_key)
    cts = sanitize_letters(ciphertext)
    if len(key) == 26 and len(set(key))==26:
        inv = {key[i]: ALPHABET[i] for i in range(26)}
        return "".join(inv[ch] for ch in cts)
    else:
        parts = [p.strip() for p in perm_key.split(",") if p.strip()!='']
        if len(parts) != 26:
            raise ValueError("Permutation key harus 26 angka indeks (0..25) dipisah koma atau 26 huruf.")
        perm = [int(x) for x in parts]
        # invert perm mapping
        invperm = [0]*26
        for i,p in enumerate(perm):
            invperm[p] = i
        out=[]
        for ch in cts:
            out.append(I2A[invperm[A2I[ch]]])
        return "".join(out)

# One-time pad - text (key read from file as letters)
def otp_encrypt_text(plaintext: str, key_letters: str) -> str:
    pts = sanitize_letters(plaintext)
    k = sanitize_letters(key_letters)
    if len(k) < len(pts):
        raise ValueError("Panjang file kunci OTP harus >= panjang pesan (huruf).")
    out=[]
    for i,ch in enumerate(pts):
        out.append(I2A[(A2I[ch] + A2I[k[i]]) % 26])
    return "".join(out)

def otp_decrypt_text(ciphertext: str, key_letters: str) -> str:
    cts = sanitize_letters(ciphertext)
    k = sanitize_letters(key_letters)
    if len(k) < len(cts):
        raise ValueError("Panjang file kunci OTP harus >= panjang pesan (huruf).")
    out=[]
    for i,ch in enumerate(cts):
        out.append(I2A[(A2I[ch] - A2I[k[i]]) % 26])
    return "".join(out)

# ---------- Byte-wise versions for file mode ----------
# These functions operate on raw bytes (0..255)

def shift_encrypt_bytes(data: bytes, k:int) -> bytes:
    k = k % 256
    return bytes((b + k) % 256 for b in data)

def shift_decrypt_bytes(data: bytes, k:int) -> bytes:
    k = k % 256
    return bytes((b - k) % 256 for b in data)

def substitution_encrypt_bytes(data: bytes, key_password: str) -> bytes:
    # Build a permutation of 0..255 seeded by key_password
    rng = random.Random(key_password)
    perm = list(range(256))
    rng.shuffle(perm)
    return bytes(perm[b] for b in data)

def substitution_decrypt_bytes(data: bytes, key_password: str) -> bytes:
    rng = random.Random(key_password)
    perm = list(range(256))
    rng.shuffle(perm)
    inv = [0]*256
    for i,p in enumerate(perm):
        inv[p] = i
    return bytes(inv[b] for b in data)

def affine_encrypt_bytes(data: bytes, a:int, b:int) -> bytes:
    if math.gcd(a,256) != 1:
        raise ValueError("Affine a harus invertibel mod 256 (gcd(a,256)=1) untuk mode file.")
    return bytes((a*bv + b) % 256 for bv in data)

def affine_decrypt_bytes(data: bytes, a:int, b:int) -> bytes:
    if math.gcd(a,256) != 1:
        raise ValueError("Affine a harus invertibel mod 256 (gcd(a,256)=1) untuk mode file.")
    a_inv = modinv(a, 256)
    return bytes((a_inv*(bv - b)) % 256 for bv in data)

def vigenere_encrypt_bytes(data: bytes, key_bytes: bytes) -> bytes:
    if len(key_bytes) == 0:
        raise ValueError("Kunci Vigenere harus tidak kosong.")
    out = bytearray(len(data))
    for i,b in enumerate(data):
        out[i] = (b + key_bytes[i % len(key_bytes)]) % 256
    return bytes(out)

def vigenere_decrypt_bytes(data: bytes, key_bytes: bytes) -> bytes:
    if len(key_bytes) == 0:
        raise ValueError("Kunci Vigenere harus tidak kosong.")
    out = bytearray(len(data))
    for i,b in enumerate(data):
        out[i] = (b - key_bytes[i % len(key_bytes)]) % 256
    return bytes(out)

def hill_encrypt_bytes(data: bytes, key_matrix: np.ndarray) -> bytes:
    n = key_matrix.shape[0]
    mod = 256
    det = matrix_mod_det(key_matrix, mod)
    if math.gcd(det, mod) != 1:
        raise ValueError("Matriks kunci Hill tidak invertibel modulo 256 (file mode).")
    # pad with zeros
    pad_len = (-len(data)) % n
    dpad = data + b'\x00'*pad_len
    out = bytearray(len(dpad))
    for i in range(0, len(dpad), n):
        block = list(dpad[i:i+n])
        vec = np.array(block, dtype=int)
        res = key_matrix.dot(vec) % mod
        for j,val in enumerate(res):
            out[i+j] = int(val)
    return bytes(out)

def hill_decrypt_bytes(data: bytes, key_matrix: np.ndarray) -> bytes:
    n = key_matrix.shape[0]
    mod = 256
    det = matrix_mod_det(key_matrix, mod)
    if math.gcd(det, mod) != 1:
        raise ValueError("Matriks kunci Hill tidak invertibel modulo 256 (file mode).")
    inv = matrix_mod_inverse(key_matrix, mod)
    out = bytearray(len(data))
    for i in range(0, len(data), n):
        block = list(data[i:i+n])
        vec = np.array(block, dtype=int)
        res = inv.dot(vec) % mod
        for j,val in enumerate(res):
            out[i+j] = int(val)
    return bytes(out)

def permutation_encrypt_bytes(data: bytes, perm_list: List[int]) -> bytes:
    # Permutation cipher on blocks: perm_list is permutation of positions [0..k-1]
    k = len(perm_list)
    if set(perm_list) != set(range(k)):
        raise ValueError("Permutation list harus permutasi 0..k-1.")
    pad_len = (-len(data)) % k
    dpad = data + b'\x00'*pad_len
    out = bytearray(len(dpad))
    for i in range(0, len(dpad), k):
        block = list(dpad[i:i+k])
        # permute: out positions j = block[perm[j]]? We'll do output[j] = block[perm_list[j]]
        for j in range(k):
            out[i+j] = block[perm_list[j]]
    return bytes(out)

def permutation_decrypt_bytes(data: bytes, perm_list: List[int]) -> bytes:
    k = len(perm_list)
    inv = [0]*k
    for i,p in enumerate(perm_list):
        inv[p] = i
    pad_len = (-len(data)) % k
    dpad = data
    out = bytearray(len(dpad))
    for i in range(0, len(dpad), k):
        block = list(dpad[i:i+k])
        for j in range(k):
            out[i+j] = block[inv[j]]
    return bytes(out)

# ---------- File container packing (store metadata + encrypted bytes) ----------
# Format: b'CRPT1' + 4-byte little-endian metadata length + metadata JSON bytes + encrypted bytes
MAGIC = b'CRPT1'

def pack_encrypted_file(encrypted_bytes: bytes, metadata: dict) -> bytes:
    meta_json = json.dumps(metadata).encode('utf-8')
    header = MAGIC + struct.pack("<I", len(meta_json))
    return header + meta_json + encrypted_bytes

def unpack_encrypted_file(container: bytes) -> Tuple[dict, bytes]:
    if not container.startswith(MAGIC):
        raise ValueError("File bukan file hasil enkripsi dari aplikasi ini (magic mismatch).")
    meta_len = struct.unpack("<I", container[len(MAGIC):len(MAGIC)+4])[0]
    meta_start = len(MAGIC) + 4
    meta_json = container[meta_start:meta_start+meta_len]
    metadata = json.loads(meta_json.decode('utf-8'))
    data = container[meta_start+meta_len:]
    return metadata, data

# ---------- Flask routes ----------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process():
    try:
        mode = request.form.get("mode")  # "text" or "file"
        cipher = request.form.get("cipher")
        action = request.form.get("action")  # encrypt or decrypt
        display_group5 = request.form.get("display_group5") == "on"
        key_input = request.form.get("key_input","").strip()
        # file upload?
        uploaded = request.files.get("file_input")
        text_input = request.form.get("text_input","")
        if mode == "text":
            plaintext = text_input or ""
            if action == "encrypt":
                if cipher == "shift":
                    k = int(key_input)
                    out = shift_encrypt_text(plaintext, k)
                elif cipher == "substitution":
                    out = substitution_encrypt_text(plaintext, key_input)
                elif cipher == "affine":
                    parts = [p.strip() for p in key_input.split(",")]
                    if len(parts) != 2:
                        raise ValueError("Affine key format: 'a,b'")
                    a,b = int(parts[0]), int(parts[1])
                    out = affine_encrypt_text(plaintext, a, b)
                elif cipher == "vigenere":
                    out = vigenere_encrypt_text(plaintext, key_input)
                elif cipher == "hill":
                    out = hill_encrypt_text(plaintext, key_input)
                elif cipher == "permutation":
                    out = permutation_encrypt_text(plaintext, key_input)
                elif cipher == "otp":
                    # key_input here should be actual letters copied/pasted OR user uploads key file: 'keyfile' field
                    # If uploaded key file provided use it
                    kfile = request.files.get("keyfile")
                    if kfile:
                        keyletters = kfile.read().decode('utf-8', errors='ignore')
                    else:
                        keyletters = key_input
                    out = otp_encrypt_text(plaintext, keyletters)
                else:
                    raise ValueError("Cipher tidak dikenali.")
                out_display = group5(out) if display_group5 else out
                return render_template("index.html", result_text=out_display, plaintext=plaintext, used_cipher=cipher, mode=mode)
            else: # decrypt
                if cipher == "shift":
                    k = int(key_input)
                    out = shift_decrypt_text(text_input, k)
                elif cipher == "substitution":
                    out = substitution_decrypt_text(text_input, key_input)
                elif cipher == "affine":
                    parts = [p.strip() for p in key_input.split(",")]
                    if len(parts) != 2:
                        raise ValueError("Affine key format: 'a,b'")
                    a,b = int(parts[0]), int(parts[1])
                    out = affine_decrypt_text(text_input, a, b)
                elif cipher == "vigenere":
                    out = vigenere_decrypt_text(text_input, key_input)
                elif cipher == "hill":
                    out = hill_decrypt_text(text_input, key_input)
                elif cipher == "permutation":
                    out = permutation_decrypt_text(text_input, key_input)
                elif cipher == "otp":
                    kfile = request.files.get("keyfile")
                    if kfile:
                        keyletters = kfile.read().decode('utf-8', errors='ignore')
                    else:
                        keyletters = key_input
                    out = otp_decrypt_text(text_input, keyletters)
                else:
                    raise ValueError("Cipher tidak dikenali.")
                return render_template("index.html", result_text=out, plaintext=text_input, used_cipher=cipher, mode=mode)

        elif mode == "file":
            if not uploaded:
                raise ValueError("Tidak ada file diupload.")
            data = uploaded.read()
            filename = uploaded.filename or "file"
            original_size = len(data)
            if action == "encrypt":
                # choose appropriate cipher for file (some adapted to bytes)
                if cipher == "shift":
                    k = int(key_input)
                    out_bytes = shift_encrypt_bytes(data, k)
                elif cipher == "substitution":
                    # key_input used as password seed for 0..255 permutation
                    out_bytes = substitution_encrypt_bytes(data, key_input or "seed")
                elif cipher == "affine":
                    parts = [p.strip() for p in key_input.split(",")]
                    if len(parts) != 2:
                        raise ValueError("Affine key format: 'a,b'")
                    a,b = int(parts[0]), int(parts[1])
                    out_bytes = affine_encrypt_bytes(data, a, b)
                elif cipher == "vigenere":
                    # key_input as string -> key bytes
                    key_bytes = key_input.encode('utf-8')
                    if 'keyfile' in request.files and request.files['keyfile']:
                        key_bytes = request.files['keyfile'].read()
                    out_bytes = vigenere_encrypt_bytes(data, key_bytes)
                elif cipher == "hill":
                    M = parse_matrix_from_key_text(key_input)
                    out_bytes = hill_encrypt_bytes(data, M)
                elif cipher == "permutation":
                    # key_input as comma list of indices defines permutation per block
                    parts = [p.strip() for p in key_input.split(",") if p.strip()!='']
                    perm = [int(x) for x in parts]
                    out_bytes = permutation_encrypt_bytes(data, perm)
                else:
                    raise ValueError("Cipher tidak dikenali atau tidak didukung untuk file mode.")
                # pack with metadata
                metadata = {"orig_name": filename, "orig_size": original_size, "cipher": cipher}
                container = pack_encrypted_file(out_bytes, metadata)
                bio = io.BytesIO(container)
                outname = filename + "." + cipher + ".enc"
                bio.seek(0)
                return send_file(bio, download_name=outname, as_attachment=True)
            else:
                # decrypt file: we expect user uploaded container produced by this app
                try:
                    metadata, enc_bytes = unpack_encrypted_file(data)
                except Exception as e:
                    # if file is raw encrypted bytes (no container), try to decrypt raw according to chosen cipher anyway
                    metadata = {"orig_name": uploaded.filename, "orig_size": None}
                    enc_bytes = data
                # decrypt according to selected cipher (we require user to choose correct cipher)
                if cipher == "shift":
                    k = int(key_input)
                    out_bytes = shift_decrypt_bytes(enc_bytes, k)
                elif cipher == "substitution":
                    out_bytes = substitution_decrypt_bytes(enc_bytes, key_input or "seed")
                elif cipher == "affine":
                    parts = [p.strip() for p in key_input.split(",")]
                    if len(parts) != 2:
                        raise ValueError("Affine key format: 'a,b'")
                    a,b = int(parts[0]), int(parts[1])
                    out_bytes = affine_decrypt_bytes(enc_bytes, a, b)
                elif cipher == "vigenere":
                    key_bytes = key_input.encode('utf-8')
                    if 'keyfile' in request.files and request.files['keyfile']:
                        key_bytes = request.files['keyfile'].read()
                    out_bytes = vigenere_decrypt_bytes(enc_bytes, key_bytes)
                elif cipher == "hill":
                    M = parse_matrix_from_key_text(key_input)
                    out_bytes = hill_decrypt_bytes(enc_bytes, M)
                elif cipher == "permutation":
                    parts = [p.strip() for p in key_input.split(",") if p.strip()!='']
                    perm = [int(x) for x in parts]
                    out_bytes = permutation_decrypt_bytes(enc_bytes, perm)
                else:
                    raise ValueError("Cipher tidak dikenali atau tidak didukung untuk file mode.")
                # trim to original size if container had it
                orig_size = metadata.get("orig_size")
                if orig_size:
                    out_bytes = out_bytes[:orig_size]
                bio = io.BytesIO(out_bytes)
                outname = metadata.get("orig_name") or "decrypted.bin"
                bio.seek(0)
                return send_file(bio, download_name=outname, as_attachment=True)
        else:
            raise ValueError("Mode tidak dikenali.")
    except Exception as e:
        flash(str(e))
        return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)

