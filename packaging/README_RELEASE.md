# Face Builder 0.0.2-beta — foto → face PES 2021

Membuat face pemain PES 2021 dari foto: memilih base yang paling mirip, membentuk wajah mengikuti foto,
menempelkan tekstur foto, memindah rambut, lalu memasangnya ke game lewat Sider.

> Versi **beta**: masih bisa ada bug. Selalu ada cadangan face lama (`<ID>.bak`) dan tombol **Kembalikan backup**.
> *English: see the short section at the bottom; the app itself can be switched to English in tab 07.*

---

## 1. Persiapan awal (sekali saja)

**Yang dibutuhkan**
- Windows 10/11 64-bit, kartu grafis yang mendukung OpenGL 2.1 (hampir semua).
- PES 2021 dengan **Sider** dan folder **livecpk** berisi face (mis. patch yang memakai
  `...\SiderAddons\livecpk\faces\Asset\model\character\face\real\<ID>\`).
  Face-face inilah yang dipakai sebagai **base** (dasar bentuk kepala, telinga, leher, rambut).
- Ruang disk ±2 GB (aplikasi ±1 GB + library + hasil).
- Tidak perlu install Python.

**Langkah**
1. Ekstrak ZIP ke folder yang bisa ditulisi, mis. `D:\Tools\FaceBuilder\` (jangan di `Program Files`).
2. Jalankan **`FaceBuilder.exe`**. (`FaceBuilderWorker.exe` dipakai otomatis oleh aplikasi, tidak perlu dibuka.)
3. Buka tab **07 PENGATURAN**:
   - **Bahasa / Language**: Indonesia atau English.
   - **Sumber base** → **Tambah folder…** → pilih folder cpk face Anda, mis. `...\SiderAddons\livecpk\faces`
     (atau langsung folder `...\face\real`).
   - Klik **Bangun / perbarui library**. Aplikasi mengindeks semua face di folder itu
     (landmark, warna kulit, siluet rambut).
     **Butuh waktu**: ±12.000 face sekitar 10–15 menit di CPU 6 core (lebih lama di CPU yang lebih kecil). Bisa dihentikan (tutup aplikasi) dan dilanjutkan nanti —
     yang sudah selesai tidak diulang. Folder baru cukup diindeks sekali.
4. Buka tab **06 PASANG KE GAME** dan isi **Folder cpk Sider** (folder yang berisi `Asset\...`, mis. `livecpk\faces`).

---

## 2. Cara pakai

| Tab | Yang dilakukan |
|---|---|
| **01 FOTO** | Tarik foto wajah ke kotak (jpg/png/webp). Foto **depan** jadi foto utama ★. Boleh tambah foto ¾ kiri/kanan untuk kedalaman bentuk & tekstur sisi wajah. Isi **Nama pemain** dan **Face ID / Player ID** (pemain di PES yang wajahnya diganti). |
| **02 GENERATE** | **⚡ BUAT FACE OTOMATIS**: memilih base & rambut termirip lalu membuat face. **NEXT** = coba base berikutnya. **Pilih manual…** = cari base/rambut sendiri (mode List / Grid). |
| **03 BENTUK & TEKSTUR** | Slider bentuk wajah (mm), opsi tekstur & warna kulit, slider bentuk & warna rambut — langsung terlihat di 3D. **TERAPKAN** untuk membuat file final. Mode *Bandingkan* menumpuk foto di atas model. |
| **04 EDIT TEKSTUR** | Rapikan tekstur: stamp/clone (Alt+klik sumber), haluskan, kuas warna, kulit base, kembalikan. Ctrl+Z / Ctrl+Y. **SIMPAN EDITAN**. |
| **05 PREVIEW** | Tampak depan / ¾ / samping. Pilih **miniface**: render sistem atau potongan foto asli (latar dihapus). |
| **06 PASANG KE GAME** | **EXPORT** ke folder hasil (+ ZIP). Centang *Install langsung ke game* untuk memasang ke Sider; face lama disimpan sebagai `<ID>.bak`. **Kembalikan backup** untuk membatalkan. |
| **07 PENGATURAN** | Bahasa, folder library, sumber base. |

Setelah install, jalankan game lewat Sider seperti biasa dan buka pemain dengan ID tersebut.

**Tips foto**: wajah lurus ke kamera, netral (mulut tertutup), cahaya rata, resolusi wajah minimal ±400 px,
tanpa kacamata/topi. Tambahkan foto ¾ (sekitar 30–60°) dan samping 90° kiri/kanan dari sesi foto yang sama:
garis luar wajahnya dipakai untuk membentuk pipi, rahang dan profil jidat–dagu (latar polos paling bagus).
Foto belakang kepala diabaikan.

---

## 3. Folder & file

| Lokasi (di samping exe) | Isi |
|---|---|
| `library\` | indeks base (dibuat oleh "Bangun library"), thumbnail |
| `work\` | face yang sedang dikerjakan per ID |
| `HASIL\` | hasil export (struktur cpk + ZIP + preview) |
| `gui_settings.json` | pengaturan |

Untuk pindah komputer cukup salin seluruh folder. Untuk update versi: ekstrak versi baru, lalu salin
`library\`, `work\` dan `gui_settings.json` dari versi lama agar tidak perlu mengindeks ulang.

---

## 4. Masalah umum

- **"Library base masih kosong"** → lakukan langkah 3 di Persiapan awal.
- **Proses gagal** → detail ada di log bagian bawah jendela. Coba **NEXT** (base lain) atau foto lain.
- **Wajah tidak terdeteksi** → foto kurang jelas/terlalu miring/terlalu kecil.
- **Face di game rusak / ingin kembali** → tab 06 → **Kembalikan backup** (ID yang sama).
- **Antivirus memblokir exe** → exe dibuat dengan PyInstaller dan belum ditandatangani; izinkan foldernya.
- Rambut yang lebih terang dari kulit (pirang platina/abu-abu) belum dikenali sebagai rambut di tekstur wajah.

---

## English (short)

1. Unzip to a writable folder and run **FaceBuilder.exe** (no Python needed).
2. Tab **07 SETTINGS**: choose English, **Base sources → Add folder…** (your Sider `livecpk\faces`), then
   **Build / update library** (about 10–15 minutes for ~12,000 faces on a 6-core CPU; resumable).
3. Tab **06**: set the **Sider cpk folder**.
4. Tab **01**: drop a front photo, set name + player ID → tab **02**: **CREATE FACE AUTOMATICALLY** →
   tweak in **03/04** → **06 EXPORT** (optionally install; the old face is kept as `<ID>.bak`, **Restore backup** undoes it).

Changes per version: see `CHANGELOG.md`.
