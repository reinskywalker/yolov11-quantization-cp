import requests
import threading
from queue import Queue

# Konfigurasi
TARGET_URL = "https://iserveu.ag-it.com"
WORDLIST_PATH = r"C:\Users\CYBERNETICS\Downloads\directory_list.txt"
THREADS = 10  # Jumlah thread (sesuaikan dengan kekuatan koneksi/PC)
MAX_DEPTH = 3

found_endpoints = []

def get_wordlist():
    try:
        with open(WORDLIST_PATH, "r") as f:
            # Mengambil tiap baris dan menghapus spasi/newline
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: File tidak ditemukan di {WORDLIST_PATH}")
        return []

def requester(url, wordlist, depth):
    if depth > MAX_DEPTH:
        return

    for word in wordlist:
        # Membersihkan slash agar tidak double
        clean_url = url.rstrip('/')
        full_url = f"{clean_url}/{word}"
        
        try:
            # Menggunakan header User-Agent agar tidak cepat di-block firewall
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            response = requests.head(full_url, headers=headers, timeout=5, allow_redirects=True)
            
            if response.status_code == 200:
                if full_url not in found_endpoints:
                    print(f"[FOUND] {full_url} (Depth: {depth})")
                    found_endpoints.append(full_url)
                    # Lanjut cari ke dalam folder yang baru ditemukan (Rekursif)
                    requester(full_url, wordlist, depth + 1)
                    
            elif response.status_code == 403:
                print(f"[FORBIDDEN] {full_url} - Folder exists but no access.")

        except requests.RequestException:
            continue

if __name__ == "__main__":
    words = get_wordlist()
    if words:
        print(f"Loaded {len(words)} words. Starting scan on {TARGET_URL}...")
        # Menjalankan scan utama
        requester(TARGET_URL, words, 1)
        print("\nScan Selesai.")